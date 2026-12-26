//! Live RFC 6762 / RFC 6763 UDP multicast mDNS (`224.0.0.251:5353`, `_cauldrun._tcp.local.`)
//! discovery codec, [`MdnsAnnouncement`], [`MdnsResponder`], and [`MdnsBrowser`].
//!
//! Strictly `#![forbid(unsafe_code)]` with bounded DNS name-pointer decompression so crafted or
//! malformed LAN packets can never cause panics or infinite loops.
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::pairing::validate_six_digit_pin;
use std::collections::{BTreeMap, HashSet};
use std::io::ErrorKind;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Standard DNS-SD / mDNS service type announced by local Cauldrun coordinators.
pub const MDNS_SERVICE_TYPE: &str = "_cauldrun._tcp.local.";

/// Standard IPv4 mDNS link-local multicast address (`224.0.0.251`).
pub const MDNS_MULTICAST_V4: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);

/// Standard UDP mDNS port (`5353`).
pub const MDNS_PORT: u16 = 5353;

const DNS_TYPE_PTR: u16 = 12;
const DNS_TYPE_TXT: u16 = 16;
const DNS_TYPE_SRV: u16 = 33;
const DNS_CLASS_IN: u16 = 1;
const DNS_CLASS_IN_FLUSH: u16 = 0x8001;
const MAX_DNS_NAME_JUMPS: usize = 16;
const MAX_DNS_PACKET_BYTES: usize = 4096;

/// mDNS / DNS-SD service discovery announcement emitted by a local coordinator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdnsAnnouncement {
    /// Human-readable coordinator instance name (e.g. `"aurora-mac-studio"`).
    pub service_name: String,
    /// Hostname or IP literal reachable on LAN / Tailscale / WireGuard.
    pub host: String,
    /// Coordinator TLS 1.3 mTLS TCP port listening for outbound worker connections.
    pub port: u16,
    /// Public commitment fingerprint of the coordinator's [`crate::TrustRoot`].
    pub coordinator_fingerprint: String,
    /// Default trust zone minted by this coordinator (e.g. `"personal"`).
    pub zone: String,
}

impl MdnsAnnouncement {
    /// Encode DNS-SD TXT key=value records (RFC 6763 length-prefixed strings).
    pub fn encode_txt_records(&self) -> Vec<u8> {
        let pairs = [
            format!("svc={}", self.service_name),
            format!("host={}", self.host),
            format!("port={}", self.port),
            format!("fp={}", self.coordinator_fingerprint),
            format!("zone={}", self.zone),
            "v=2".to_owned(),
        ];

        let mut out = Vec::new();

        for entry in pairs {
            let bytes = entry.as_bytes();
            let len = bytes.len().min(255) as u8;
            out.push(len);
            out.extend_from_slice(&bytes[..len as usize]);
        }

        out
    }

    /// Decode an [`MdnsAnnouncement`] from RFC 6763 DNS-SD TXT records.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if records are truncated or missing required fields.
    pub fn decode_txt_records(mut raw: &[u8]) -> Result<Self, ClusterError> {
        let mut map = BTreeMap::new();

        while !raw.is_empty() {
            let len = raw[0] as usize;
            raw = &raw[1..];

            if len > raw.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated mDNS TXT record".into(),
                });
            }

            let entry = std::str::from_utf8(&raw[..len]).map_err(|_| ClusterError::Protocol {
                message: "invalid UTF-8 in mDNS TXT record".into(),
            })?;
            raw = &raw[len..];

            if let Some((k, v)) = entry.split_once('=') {
                map.insert(k.to_owned(), v.to_owned());
            }
        }

        let service_name = map.remove("svc").ok_or_else(|| ClusterError::Protocol {
            message: "missing `svc` in mDNS TXT record".into(),
        })?;
        let host = map.remove("host").ok_or_else(|| ClusterError::Protocol {
            message: "missing `host` in mDNS TXT record".into(),
        })?;
        let port = map
            .remove("port")
            .and_then(|p| p.parse::<u16>().ok())
            .ok_or_else(|| ClusterError::Protocol {
                message: "missing or invalid `port` in mDNS TXT record".into(),
            })?;
        let coordinator_fingerprint = map.remove("fp").ok_or_else(|| ClusterError::Protocol {
            message: "missing `fp` in mDNS TXT record".into(),
        })?;
        let zone = map.remove("zone").unwrap_or_else(|| "personal".to_owned());

        Ok(Self {
            service_name,
            host,
            port,
            coordinator_fingerprint,
            zone,
        })
    }

    /// Format a compact QR-code / clipboard pairing URI carrying a 1-time 6-digit PIN.
    pub fn to_pairing_uri(&self, pin: &str) -> String {
        format!(
            "cauldrun://pair?host={}&port={}&pin={}&fp={}&zone={}&svc={}",
            self.host, self.port, pin, self.coordinator_fingerprint, self.zone, self.service_name
        )
    }

    /// Parse a `cauldrun://pair?...` URI back into `(MdnsAnnouncement, pin)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if the URI scheme or required parameters are invalid.
    pub fn parse_pairing_uri(uri: &str) -> Result<(Self, String), ClusterError> {
        let query =
            uri.strip_prefix("cauldrun://pair?")
                .ok_or_else(|| ClusterError::PairingFailed {
                    message: "pairing URI must start with `cauldrun://pair?`".into(),
                })?;

        let mut map = BTreeMap::new();
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                map.insert(k, v);
            }
        }

        let host = map
            .get("host")
            .copied()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `host` in pairing URI".into(),
            })?;

        let port = map
            .get("port")
            .and_then(|p| p.parse::<u16>().ok())
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing or invalid `port` in pairing URI".into(),
            })?;

        let pin = map
            .get("pin")
            .copied()
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `pin` in pairing URI".into(),
            })?;
        validate_six_digit_pin(pin)?;

        let fp = map
            .get("fp")
            .copied()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `fp` in pairing URI".into(),
            })?;

        let zone = map.get("zone").copied().unwrap_or("personal");
        let svc = map.get("svc").copied().unwrap_or("cauldrun-coordinator");

        Ok((
            Self {
                service_name: svc.to_owned(),
                host: host.to_owned(),
                port,
                coordinator_fingerprint: fp.to_owned(),
                zone: zone.to_owned(),
            },
            pin.to_owned(),
        ))
    }
}

/// Encode an RFC 1035 / RFC 6762 mDNS PTR query packet for `service_type`
/// (typically [`MDNS_SERVICE_TYPE`]).
pub fn encode_mdns_query(service_type: &str) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(64);

    // Header: ID=0, Flags=0 (standard query), QDCOUNT=1, ANCOUNT=0, NSCOUNT=0, ARCOUNT=0.
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());

    write_dns_name(&mut pkt, service_type);
    pkt.extend_from_slice(&DNS_TYPE_PTR.to_be_bytes());
    // Set QU unicast-response bit (0x8001) so responders can reply directly on busy Wi-Fi.
    pkt.extend_from_slice(&DNS_CLASS_IN_FLUSH.to_be_bytes());

    pkt
}

/// Encode an RFC 6762 / RFC 6763 mDNS response packet advertising `announcement` with PTR, SRV,
/// and TXT resource records.
pub fn encode_mdns_response(announcement: &MdnsAnnouncement, ttl_secs: u32) -> Vec<u8> {
    let instance_fqdn = format!(
        "{}.{MDNS_SERVICE_TYPE}",
        sanitize_dns_label(&announcement.service_name)
    );
    let mut pkt = Vec::with_capacity(256);

    // Header: ID=0, Flags=0x8400 (QR=1, AA=1), QDCOUNT=0, ANCOUNT=3 (PTR + SRV + TXT).
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0x8400u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&3u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());

    // 1. PTR record: `_cauldrun._tcp.local.` -> `<instance>._cauldrun._tcp.local.`
    let mut ptr_rdata = Vec::new();
    write_dns_name(&mut ptr_rdata, &instance_fqdn);
    write_dns_rr(
        &mut pkt,
        MDNS_SERVICE_TYPE,
        DNS_TYPE_PTR,
        DNS_CLASS_IN,
        ttl_secs,
        &ptr_rdata,
    );

    // 2. SRV record: `<instance>._cauldrun._tcp.local.` -> (priority=0, weight=0, port, host)
    let mut srv_rdata = Vec::new();
    srv_rdata.extend_from_slice(&0u16.to_be_bytes());
    srv_rdata.extend_from_slice(&0u16.to_be_bytes());
    srv_rdata.extend_from_slice(&announcement.port.to_be_bytes());
    write_dns_name(&mut srv_rdata, &announcement.host);
    write_dns_rr(
        &mut pkt,
        &instance_fqdn,
        DNS_TYPE_SRV,
        DNS_CLASS_IN_FLUSH,
        ttl_secs,
        &srv_rdata,
    );

    // 3. TXT record carrying canonical key=value metadata.
    let txt_rdata = announcement.encode_txt_records();
    write_dns_rr(
        &mut pkt,
        &instance_fqdn,
        DNS_TYPE_TXT,
        DNS_CLASS_IN_FLUSH,
        ttl_secs,
        &txt_rdata,
    );

    pkt
}

/// Return `true` if `packet` is a DNS query asking for [`MDNS_SERVICE_TYPE`].
pub fn is_mdns_service_query(packet: &[u8]) -> bool {
    if packet.len() < 12 || packet.len() > MAX_DNS_PACKET_BYTES {
        return false;
    }

    let flags = u16::from_be_bytes([packet[2], packet[3]]);
    if (flags & 0x8000) != 0 {
        return false;
    }

    let qdcount = u16::from_be_bytes([packet[4], packet[5]]) as usize;
    let mut pos = 12usize;

    for _ in 0..qdcount.min(16) {
        let Ok(name) = read_dns_name(packet, &mut pos) else {
            return false;
        };
        if pos + 4 > packet.len() {
            return false;
        }
        let qtype = u16::from_be_bytes([packet[pos], packet[pos + 1]]);
        pos += 4;

        if (qtype == DNS_TYPE_PTR || qtype == 255)
            && name.eq_ignore_ascii_case(MDNS_SERVICE_TYPE.trim_end_matches('.'))
        {
            return true;
        }
    }

    false
}

/// Decode all valid Cauldrun [`MdnsAnnouncement`] records contained in an RFC 6762 mDNS response
/// packet.
///
/// # Errors
///
/// Returns [`ClusterError::Protocol`] if the DNS packet header or resource records are malformed
/// or truncated.
pub fn decode_mdns_response(packet: &[u8]) -> Result<Vec<MdnsAnnouncement>, ClusterError> {
    if packet.len() < 12 || packet.len() > MAX_DNS_PACKET_BYTES {
        return Err(ClusterError::Protocol {
            message: format!("invalid mDNS packet length {}", packet.len()),
        });
    }

    let flags = u16::from_be_bytes([packet[2], packet[3]]);
    if (flags & 0x8000) == 0 {
        return Err(ClusterError::Protocol {
            message: "expected mDNS response packet (QR=1)".into(),
        });
    }

    let qdcount = u16::from_be_bytes([packet[4], packet[5]]) as usize;
    let ancount = u16::from_be_bytes([packet[6], packet[7]]) as usize;
    let nscount = u16::from_be_bytes([packet[8], packet[9]]) as usize;
    let arcount = u16::from_be_bytes([packet[10], packet[11]]) as usize;
    let total_rrs = ancount.saturating_add(nscount).saturating_add(arcount);

    if qdcount > 64 || total_rrs > 128 {
        return Err(ClusterError::Protocol {
            message: "excessive mDNS record count".into(),
        });
    }

    let mut pos = 12usize;

    for _ in 0..qdcount {
        let _ = read_dns_name(packet, &mut pos)?;
        if pos + 4 > packet.len() {
            return Err(ClusterError::Protocol {
                message: "truncated mDNS question section".into(),
            });
        }
        pos += 4;
    }

    let mut announcements = Vec::new();
    let mut srv_ports: BTreeMap<String, (String, u16)> = BTreeMap::new();
    let mut txt_records: Vec<(String, MdnsAnnouncement)> = Vec::new();

    for _ in 0..total_rrs {
        let rr_name = read_dns_name(packet, &mut pos)?;
        if pos + 10 > packet.len() {
            return Err(ClusterError::Protocol {
                message: "truncated mDNS resource record header".into(),
            });
        }

        let rtype = u16::from_be_bytes([packet[pos], packet[pos + 1]]);
        let _rclass = u16::from_be_bytes([packet[pos + 2], packet[pos + 3]]);
        let _ttl = u32::from_be_bytes([
            packet[pos + 4],
            packet[pos + 5],
            packet[pos + 6],
            packet[pos + 7],
        ]);
        let rdlength = u16::from_be_bytes([packet[pos + 8], packet[pos + 9]]) as usize;
        pos += 10;

        let rdata_end = pos
            .checked_add(rdlength)
            .ok_or_else(|| ClusterError::Protocol {
                message: "mDNS rdlength overflow".into(),
            })?;
        if rdata_end > packet.len() {
            return Err(ClusterError::Protocol {
                message: "truncated mDNS rdata".into(),
            });
        }

        let rdata_start = pos;
        pos = rdata_end;

        match rtype {
            DNS_TYPE_TXT => {
                if let Ok(ann) =
                    MdnsAnnouncement::decode_txt_records(&packet[rdata_start..rdata_end])
                {
                    txt_records.push((rr_name.to_ascii_lowercase(), ann));
                }
            }
            DNS_TYPE_SRV if rdlength >= 6 => {
                let port = u16::from_be_bytes([packet[rdata_start + 4], packet[rdata_start + 5]]);
                let mut target_pos = rdata_start + 6;
                if let Ok(target) = read_dns_name(packet, &mut target_pos) {
                    srv_ports.insert(rr_name.to_ascii_lowercase(), (target, port));
                }
            }
            _ => {}
        }
    }

    for (key, mut ann) in txt_records {
        if let Some((_host, srv_port)) = srv_ports.get(&key)
            && ann.port == 0
        {
            ann.port = *srv_port;
        }
        announcements.push(ann);
    }

    Ok(announcements)
}

/// Live UDP mDNS responder advertising a local Cauldrun coordinator on `224.0.0.251:5353`
/// (or a custom loopback socket for deterministic CI tests).
pub struct MdnsResponder {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MdnsResponder {
    /// Start advertising `announcement` on standard IPv4 mDNS multicast (`224.0.0.251:5353`).
    ///
    /// Falls back cleanly to an ephemeral local port when port `5353` is already bound by an OS
    /// mDNS daemon (`mDNSResponder` / `avahi-daemon`), while still joining the multicast group
    /// and emitting standards-compliant multicast announcements.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if UDP socket creation fails.
    pub fn start_multicast(announcement: MdnsAnnouncement) -> Result<Self, ClusterError> {
        let socket = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, MDNS_PORT))
            .or_else(|_| UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)))?;

        let _ = socket.join_multicast_v4(&MDNS_MULTICAST_V4, &Ipv4Addr::UNSPECIFIED);
        let _ = socket.set_multicast_loop_v4(true);
        let _ = socket.set_multicast_ttl_v4(255);

        let target = SocketAddr::V4(SocketAddrV4::new(MDNS_MULTICAST_V4, MDNS_PORT));
        Self::spawn_responder(socket, target, announcement, Duration::from_secs(2))
    }

    /// Start an [`MdnsResponder`] bound to `bind_addr` answering PTR queries and periodically
    /// sending announcements to `announce_target` (ideal for loopback/CI testing).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if binding `bind_addr` fails.
    pub fn start_on(
        bind_addr: SocketAddr,
        announce_target: Option<SocketAddr>,
        announcement: MdnsAnnouncement,
        announce_interval: Duration,
    ) -> Result<Self, ClusterError> {
        let socket = UdpSocket::bind(bind_addr)?;
        let target = announce_target.unwrap_or_else(|| socket.local_addr().unwrap_or(bind_addr));

        Self::spawn_responder(socket, target, announcement, announce_interval)
    }

    fn spawn_responder(
        socket: UdpSocket,
        target: SocketAddr,
        announcement: MdnsAnnouncement,
        announce_interval: Duration,
    ) -> Result<Self, ClusterError> {
        let local_addr = socket.local_addr()?;
        socket.set_read_timeout(Some(Duration::from_millis(25)))?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let sd = Arc::clone(&shutdown);
        let packet = encode_mdns_response(&announcement, 120);
        let interval = announce_interval.max(Duration::from_millis(50));

        let handle = thread::Builder::new()
            .name("cauldrun-mdns-responder".into())
            .spawn(move || {
                let _ = socket.send_to(&packet, target);
                let mut last_broadcast = Instant::now();
                let mut buf = [0u8; MAX_DNS_PACKET_BYTES];

                while !sd.load(Ordering::Acquire) {
                    if last_broadcast.elapsed() >= interval {
                        let _ = socket.send_to(&packet, target);
                        last_broadcast = Instant::now();
                    }

                    match socket.recv_from(&mut buf) {
                        Ok((n, peer)) => {
                            if is_mdns_service_query(&buf[..n]) {
                                let _ = socket.send_to(&packet, peer);
                            }
                        }
                        Err(err)
                            if matches!(
                                err.kind(),
                                ErrorKind::WouldBlock | ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(ClusterError::Io)?;

        Ok(Self {
            local_addr,
            shutdown,
            thread: Some(handle),
        })
    }

    /// Local UDP socket address bound by this responder.
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Stop broadcasting and join the background responder thread.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MdnsResponder {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

/// Live UDP mDNS browser discovering local Cauldrun coordinators announcing [`MDNS_SERVICE_TYPE`].
pub struct MdnsBrowser;

impl MdnsBrowser {
    /// Broadcast a DNS-SD PTR query to `224.0.0.251:5353` and collect deduplicated coordinator
    /// announcements until `timeout` elapses.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if UDP socket creation fails.
    pub fn discover_multicast(timeout: Duration) -> Result<Vec<MdnsAnnouncement>, ClusterError> {
        let target = SocketAddr::V4(SocketAddrV4::new(MDNS_MULTICAST_V4, MDNS_PORT));
        let bind = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0));

        Self::discover_on(bind, target, timeout)
    }

    /// Send a DNS-SD PTR query from `bind_addr` to `query_target` and collect deduplicated
    /// [`MdnsAnnouncement`] responses until `timeout` elapses.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if UDP socket binding or sending fails.
    pub fn discover_on(
        bind_addr: SocketAddr,
        query_target: SocketAddr,
        timeout: Duration,
    ) -> Result<Vec<MdnsAnnouncement>, ClusterError> {
        let socket = UdpSocket::bind(bind_addr)?;
        if let SocketAddr::V4(v4) = query_target
            && v4.ip().is_multicast()
        {
            let _ = socket.join_multicast_v4(v4.ip(), &Ipv4Addr::UNSPECIFIED);
            let _ = socket.set_multicast_loop_v4(true);
        }

        socket.set_read_timeout(Some(Duration::from_millis(25)))?;

        let query = encode_mdns_query(MDNS_SERVICE_TYPE);
        let _ = socket.send_to(&query, query_target);

        let deadline = Instant::now() + timeout;
        let mut seen = HashSet::new();
        let mut results = Vec::new();
        let mut buf = [0u8; MAX_DNS_PACKET_BYTES];

        while Instant::now() < deadline {
            match socket.recv_from(&mut buf) {
                Ok((n, _peer)) => {
                    if let Ok(found) = decode_mdns_response(&buf[..n]) {
                        for ann in found {
                            let dedup_key = (
                                ann.coordinator_fingerprint.clone(),
                                ann.host.clone(),
                                ann.port,
                            );
                            if seen.insert(dedup_key) {
                                results.push(ann);
                            }
                        }
                    }
                }
                Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(_) => break,
            }
        }

        Ok(results)
    }
}

fn sanitize_dns_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(63)
        .collect();

    if cleaned.is_empty() {
        "cauldrun".to_owned()
    } else {
        cleaned
    }
}

fn write_dns_name(out: &mut Vec<u8>, name: &str) {
    for label in name.trim_end_matches('.').split('.') {
        if label.is_empty() {
            continue;
        }
        let bytes = label.as_bytes();
        let len = bytes.len().min(63);
        out.push(len as u8);
        out.extend_from_slice(&bytes[..len]);
    }
    out.push(0);
}

fn write_dns_rr(
    out: &mut Vec<u8>,
    name: &str,
    rtype: u16,
    rclass: u16,
    ttl_secs: u32,
    rdata: &[u8],
) {
    write_dns_name(out, name);
    out.extend_from_slice(&rtype.to_be_bytes());
    out.extend_from_slice(&rclass.to_be_bytes());
    out.extend_from_slice(&ttl_secs.to_be_bytes());
    let rdlen = rdata.len().min(u16::MAX as usize) as u16;
    out.extend_from_slice(&rdlen.to_be_bytes());
    out.extend_from_slice(&rdata[..rdlen as usize]);
}

fn read_dns_name(packet: &[u8], cursor: &mut usize) -> Result<String, ClusterError> {
    let mut labels = Vec::new();
    let mut pos = *cursor;
    let mut jumped = false;
    let mut jumps = 0usize;

    loop {
        if pos >= packet.len() {
            return Err(ClusterError::Protocol {
                message: "truncated DNS name".into(),
            });
        }

        let len = packet[pos];
        if len == 0 {
            if !jumped {
                *cursor = pos + 1;
            }
            break;
        }

        if (len & 0xC0) == 0xC0 {
            if pos + 1 >= packet.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated DNS compression pointer".into(),
                });
            }
            jumps += 1;
            if jumps > MAX_DNS_NAME_JUMPS {
                return Err(ClusterError::Protocol {
                    message: "DNS compression pointer loop detected".into(),
                });
            }

            let ptr = (usize::from(len & 0x3F) << 8) | usize::from(packet[pos + 1]);
            if ptr >= packet.len() {
                return Err(ClusterError::Protocol {
                    message: "out-of-bounds DNS compression pointer".into(),
                });
            }

            if !jumped {
                *cursor = pos + 2;
                jumped = true;
            }
            pos = ptr;
            continue;
        }

        if (len & 0xC0) != 0 {
            return Err(ClusterError::Protocol {
                message: "invalid DNS label length flags".into(),
            });
        }

        let label_len = len as usize;
        let start = pos + 1;
        let end = start + label_len;
        if end > packet.len() {
            return Err(ClusterError::Protocol {
                message: "truncated DNS label bytes".into(),
            });
        }

        let label =
            std::str::from_utf8(&packet[start..end]).map_err(|_| ClusterError::Protocol {
                message: "invalid UTF-8 DNS label".into(),
            })?;
        labels.push(label.to_owned());
        pos = end;
        if !jumped {
            *cursor = pos;
        }
    }

    Ok(labels.join("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdns_packet_codec_and_pairing_uri_roundtrip_cleanly() {
        let ann = MdnsAnnouncement {
            service_name: "mac-studio".into(),
            host: "192.168.1.42".into(),
            port: 9443,
            coordinator_fingerprint: "0123456789abcdef".into(),
            zone: "personal".into(),
        };

        let txt = ann.encode_txt_records();
        let decoded_txt = MdnsAnnouncement::decode_txt_records(&txt).expect("decode TXT");
        assert_eq!(decoded_txt, ann);

        let pkt = encode_mdns_response(&ann, 120);
        let decoded_pkt = decode_mdns_response(&pkt).expect("decode DNS-SD response");
        assert_eq!(decoded_pkt, vec![ann.clone()]);

        let query = encode_mdns_query(MDNS_SERVICE_TYPE);
        assert!(is_mdns_service_query(&query));
        assert!(!is_mdns_service_query(&pkt));

        let uri = ann.to_pairing_uri("482913");
        let (parsed, pin) = MdnsAnnouncement::parse_pairing_uri(&uri).expect("parse URI");
        assert_eq!(parsed, ann);
        assert_eq!(pin, "482913");
    }

    #[test]
    fn mdns_decoder_rejects_compression_pointer_loops_without_panicking() {
        // Malformed response whose RR name points straight back to itself (offset 12).
        let mut pkt = vec![0u8; 16];
        pkt[2] = 0x84; // QR=1, AA=1
        pkt[7] = 1; // ANCOUNT=1
        pkt[12] = 0xC0;
        pkt[13] = 12;

        assert!(decode_mdns_response(&pkt).is_err());
    }

    #[test]
    fn live_udp_mdns_responder_and_browser_discover_on_loopback() {
        let ann = MdnsAnnouncement {
            service_name: "aurora-mac-m6".into(),
            host: "127.0.0.1".into(),
            port: 9443,
            coordinator_fingerprint: "abcdef0123456789".into(),
            zone: "personal".into(),
        };

        let responder = MdnsResponder::start_on(
            "127.0.0.1:0".parse().unwrap(),
            None,
            ann.clone(),
            Duration::from_secs(10),
        )
        .expect("start loopback mDNS responder");

        let found = MdnsBrowser::discover_on(
            "127.0.0.1:0".parse().unwrap(),
            responder.local_addr(),
            Duration::from_millis(250),
        )
        .expect("discover via loopback UDP");

        responder.shutdown();
        assert_eq!(found, vec![ann]);
    }
}
