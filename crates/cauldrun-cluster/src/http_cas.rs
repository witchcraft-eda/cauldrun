//! Zero-bloat presigned HTTP/1.1 + TLS 1.3 object-store [`BlobStoreBackend`] (`HttpPresignedCas`)
//! for S3, Cloudflare R2, Google Cloud Storage, and MinIO — zero cloud SDK dependencies and
//! strictly `#![forbid(unsafe_code)]`.
//!
//! Supports both plain `http://` (for local MinIO / loopback testing) and `https://` over
//! pure-Rust `rustls` TLS 1.3, plus client-side `ChaCha20-Poly1305` envelope encryption so
//! remote object storage sees **only authenticated ciphertext**.
#![forbid(unsafe_code)]

use crate::cas::BlobStoreBackend;
use crate::crypto::{EncryptedEnvelope, EnvelopeKey};
use crate::protocol::MAX_FRAME_BYTES;
use crate::tls::{build_ca_pinned_client_config, tls_crypto_provider};
use crate::{BlobDigest, BlobStoreStats, ClusterError};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use rustls_pki_types::ServerName;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Pluggable presigned URL minting seam for S3, Cloudflare R2, GCS, or MinIO object storage.
pub trait PresignedUrlProvider: Send + Sync {
    /// Return a presigned `PUT` URL for uploading `digest`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if URL generation fails.
    fn put_url(&self, digest: &BlobDigest) -> Result<String, ClusterError>;

    /// Return a presigned `GET` URL for downloading `digest`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if URL generation fails.
    fn get_url(&self, digest: &BlobDigest) -> Result<String, ClusterError>;

    /// Return a presigned `HEAD` URL for checking existence of `digest`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if URL generation fails.
    fn head_url(&self, digest: &BlobDigest) -> Result<String, ClusterError>;

    /// Return a presigned `DELETE` URL for removing `digest`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if URL generation fails.
    fn delete_url(&self, digest: &BlobDigest) -> Result<String, ClusterError>;
}

/// Simple prefix-based [`PresignedUrlProvider`] mapping `<base_url>/<sha256_hex>[<query>]`
/// (useful for local MinIO, loopback HTTP object stores, and static token endpoints).
#[derive(Clone, Debug)]
pub struct StaticPrefixUrlProvider {
    base_url: String,
    query_suffix: Option<String>,
}

impl StaticPrefixUrlProvider {
    /// Create a provider targeting `<base_url>/<sha256_hex>` (trailing `/` trimmed).
    pub fn new(base_url: impl Into<String>) -> Self {
        let base = base_url.into().trim_end_matches('/').to_owned();
        Self {
            base_url: base,
            query_suffix: None,
        }
    }

    /// Append a static query string (without leading `?`, e.g. `"token=abc"`) to generated URLs.
    #[must_use]
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query_suffix = Some(query.into());
        self
    }

    fn format_url(&self, digest: &BlobDigest) -> String {
        match &self.query_suffix {
            Some(q) => format!("{}/{}?{q}", self.base_url, digest.to_hex()),
            None => format!("{}/{}", self.base_url, digest.to_hex()),
        }
    }
}

impl PresignedUrlProvider for StaticPrefixUrlProvider {
    fn put_url(&self, digest: &BlobDigest) -> Result<String, ClusterError> {
        Ok(self.format_url(digest))
    }

    fn get_url(&self, digest: &BlobDigest) -> Result<String, ClusterError> {
        Ok(self.format_url(digest))
    }

    fn head_url(&self, digest: &BlobDigest) -> Result<String, ClusterError> {
        Ok(self.format_url(digest))
    }

    fn delete_url(&self, digest: &BlobDigest) -> Result<String, ClusterError> {
        Ok(self.format_url(digest))
    }
}

/// Zero-bloat HTTP/1.1 + TLS 1.3 [`BlobStoreBackend`] talking to any presigned-URL object store
/// (S3, Cloudflare R2, GCS, MinIO) without giant cloud SDKs.
pub struct HttpPresignedCas<P: PresignedUrlProvider> {
    provider: P,
    timeout: Duration,
    tls_config: Option<Arc<ClientConfig>>,
    put_calls: AtomicU64,
    dedup_hits: AtomicU64,
    missing_probes: AtomicU64,
    bytes_received: AtomicU64,
}

impl<P: PresignedUrlProvider> HttpPresignedCas<P> {
    /// Create an [`HttpPresignedCas`] using `provider` with a default `30 s` I/O timeout.
    pub fn new(provider: P) -> Self {
        Self {
            provider,
            timeout: Duration::from_secs(30),
            tls_config: None,
            put_calls: AtomicU64::new(0),
            dedup_hits: AtomicU64::new(0),
            missing_probes: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
        }
    }

    /// Override the TCP connect / read / write timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Pin HTTPS requests to a custom DER-encoded X.509 CA root certificate (ideal for private
    /// MinIO / internal TLS 1.3 object stores).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Tls`] if `ca_cert_der` is not a valid X.509 certificate.
    pub fn with_pinned_ca_cert_der(mut self, ca_cert_der: &[u8]) -> Result<Self, ClusterError> {
        self.tls_config = Some(build_ca_pinned_client_config(ca_cert_der)?);
        Ok(self)
    }

    /// Client-side encrypt `plaintext` using `ChaCha20-Poly1305` ([`EncryptedEnvelope`]) and
    /// upload **only authenticated ciphertext** to the presigned object store, returning
    /// `(envelope_digest, plaintext_digest)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] / [`ClusterError::Protocol`] / [`ClusterError::Tls`] on upload
    /// failure.
    pub fn put_encrypted(
        &self,
        plaintext: &[u8],
        aad: &[u8],
        dek: &EnvelopeKey,
        nonce: [u8; 12],
        authorized_zones: &[(&str, &EnvelopeKey)],
    ) -> Result<(BlobDigest, BlobDigest), ClusterError> {
        let envelope = EncryptedEnvelope::seal(plaintext, aad, dek, nonce, authorized_zones);
        let plaintext_digest = envelope.plaintext_digest;
        let bytes = envelope.to_bytes();
        let envelope_digest = BlobDigest::compute(&bytes);

        self.put_verified(envelope_digest, bytes)?;
        Ok((envelope_digest, plaintext_digest))
    }

    /// Download an encrypted envelope from object storage by `envelope_digest`, verify its
    /// SHA-256 integrity, unwrap the DEK for `(zone, kek)`, and return the verified plaintext.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`], [`ClusterError::UnauthorizedTrustZone`],
    /// [`ClusterError::EnvelopeAuthFailed`], or transport errors on failure.
    pub fn get_decrypted(
        &self,
        envelope_digest: &BlobDigest,
        zone: &str,
        kek: &EnvelopeKey,
    ) -> Result<Vec<u8>, ClusterError> {
        let raw = self
            .get(envelope_digest)?
            .ok_or_else(|| ClusterError::Protocol {
                message: format!("encrypted envelope {envelope_digest} not found in HTTP CAS"),
            })?;
        let env = EncryptedEnvelope::from_bytes(&raw)?;
        env.open(zone, kek)
    }

    fn execute_http(
        &self,
        method: &str,
        url: &str,
        body: Option<&[u8]>,
    ) -> Result<HttpResponse, ClusterError> {
        let parsed = parse_http_url(url)?;
        let addr_str = format!("{}:{}", parsed.host, parsed.port);
        let sock_addr =
            addr_str
                .to_socket_addrs()?
                .next()
                .ok_or_else(|| ClusterError::Protocol {
                    message: format!("could not resolve HTTP CAS host `{}`", parsed.host),
                })?;

        let stream = TcpStream::connect_timeout(&sock_addr, self.timeout)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let host_header =
            if (parsed.is_https && parsed.port == 443) || (!parsed.is_https && parsed.port == 80) {
                parsed.host.clone()
            } else {
                format!("{}:{}", parsed.host, parsed.port)
            };

        let mut req_head = format!(
            "{method} {} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n",
            parsed.path_and_query
        );
        if let Some(payload) = body {
            req_head.push_str(&format!(
                "Content-Type: application/octet-stream\r\nContent-Length: {}\r\n",
                payload.len()
            ));
        } else if method == "PUT" {
            req_head.push_str("Content-Length: 0\r\n");
        }
        req_head.push_str("\r\n");

        if parsed.is_https {
            let tls_cfg = match &self.tls_config {
                Some(cfg) => Arc::clone(cfg),
                None => {
                    let provider = tls_crypto_provider();
                    let cfg = ClientConfig::builder_with_provider(provider)
                        .with_protocol_versions(&[&rustls::version::TLS13])
                        .map_err(|err| ClusterError::Tls {
                            message: format!("TLS 1.3 client config failed: {err}"),
                        })?
                        .with_root_certificates(RootCertStore::empty())
                        .with_no_client_auth();
                    Arc::new(cfg)
                }
            };

            let server_name = if let Ok(ip) = parsed.host.parse::<IpAddr>() {
                ServerName::from(ip)
            } else {
                ServerName::try_from(parsed.host.clone()).map_err(|_| ClusterError::Tls {
                    message: format!("invalid TLS server name `{}`", parsed.host),
                })?
            };

            let conn =
                ClientConnection::new(tls_cfg, server_name).map_err(|err| ClusterError::Tls {
                    message: format!("TLS client connection failed: {err}"),
                })?;
            let mut tls_stream = StreamOwned::new(conn, stream);

            send_request_and_read_response(&mut tls_stream, req_head.as_bytes(), body, method)
        } else {
            let mut tcp = stream;
            send_request_and_read_response(&mut tcp, req_head.as_bytes(), body, method)
        }
    }
}

impl<P: PresignedUrlProvider> BlobStoreBackend for HttpPresignedCas<P> {
    fn put_verified(&self, digest: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError> {
        let actual = BlobDigest::compute(&data);
        if actual != digest {
            return Err(ClusterError::DigestMismatch {
                expected: digest,
                actual,
            });
        }

        let url = self.provider.put_url(&digest)?;
        let resp = self.execute_http("PUT", &url, Some(&data))?;

        if (200..300).contains(&resp.status) {
            self.put_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes_received
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            Ok(true)
        } else {
            Err(ClusterError::Protocol {
                message: format!("HTTP CAS PUT {digest} failed with status {}", resp.status),
            })
        }
    }

    fn get(&self, digest: &BlobDigest) -> Result<Option<Arc<[u8]>>, ClusterError> {
        let url = self.provider.get_url(digest)?;
        let resp = self.execute_http("GET", &url, None)?;

        if resp.status == 404 {
            return Ok(None);
        }

        if !(200..300).contains(&resp.status) {
            return Err(ClusterError::Protocol {
                message: format!("HTTP CAS GET {digest} failed with status {}", resp.status),
            });
        }

        let actual = BlobDigest::compute(&resp.body);
        if actual != *digest {
            return Err(ClusterError::DigestMismatch {
                expected: *digest,
                actual,
            });
        }

        Ok(Some(Arc::from(resp.body)))
    }

    fn contains(&self, digest: &BlobDigest) -> bool {
        let Ok(url) = self.provider.head_url(digest) else {
            return false;
        };

        match self.execute_http("HEAD", &url, None) {
            Ok(resp) => (200..300).contains(&resp.status),
            Err(_) => false,
        }
    }

    fn missing(&self, digests: &[BlobDigest]) -> Vec<BlobDigest> {
        let mut out = Vec::new();

        for &d in digests {
            if self.contains(&d) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.missing_probes.fetch_add(1, Ordering::Relaxed);
                out.push(d);
            }
        }

        out
    }

    fn delete(&self, digest: &BlobDigest) -> Result<bool, ClusterError> {
        let url = self.provider.delete_url(digest)?;
        let resp = self.execute_http("DELETE", &url, None)?;

        if resp.status == 404 {
            Ok(false)
        } else if (200..300).contains(&resp.status) {
            Ok(true)
        } else {
            Err(ClusterError::Protocol {
                message: format!(
                    "HTTP CAS DELETE {digest} failed with status {}",
                    resp.status
                ),
            })
        }
    }

    fn stats(&self) -> BlobStoreStats {
        BlobStoreStats {
            blobs_stored: 0,
            total_bytes: 0,
            put_calls: self.put_calls.load(Ordering::Relaxed),
            dedup_hits: self.dedup_hits.load(Ordering::Relaxed),
            missing_probes: self.missing_probes.load(Ordering::Relaxed),
            bytes_received: self.bytes_received.load(Ordering::Relaxed),
        }
    }
}

struct ParsedUrl {
    is_https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, ClusterError> {
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(ClusterError::Protocol {
            message: format!("HTTP CAS URL must use http:// or https://: `{url}`"),
        });
    };

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };

    if authority.is_empty() {
        return Err(ClusterError::Protocol {
            message: format!("missing host in HTTP CAS URL `{url}`"),
        });
    }

    let default_port = if is_https { 443 } else { 80 };

    let (host, port) = if let Some(bracket_end) = authority.strip_prefix('[') {
        let Some((ip_part, after)) = bracket_end.split_once(']') else {
            return Err(ClusterError::Protocol {
                message: format!("malformed IPv6 host in URL `{url}`"),
            });
        };
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str.parse::<u16>().map_err(|_| ClusterError::Protocol {
                message: format!("invalid port `{p_str}` in URL `{url}`"),
            })?
        } else {
            default_port
        };
        (ip_part.to_owned(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str.parse::<u16>().map_err(|_| ClusterError::Protocol {
            message: format!("invalid port `{p_str}` in URL `{url}`"),
        })?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };

    Ok(ParsedUrl {
        is_https,
        host,
        port,
        path_and_query,
    })
}

fn send_request_and_read_response<S: Read + Write>(
    stream: &mut S,
    head: &[u8],
    body: Option<&[u8]>,
    method: &str,
) -> Result<HttpResponse, ClusterError> {
    stream.write_all(head)?;
    if let Some(payload) = body {
        stream.write_all(payload)?;
    }
    stream.flush()?;

    let mut raw = Vec::new();
    let mut header_end: Option<usize> = None;
    let mut buf = [0u8; 4096];

    while header_end.is_none() {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if raw.len() > 64 * 1024 && find_header_end(&raw).is_none() {
            return Err(ClusterError::Protocol {
                message: "HTTP CAS response headers exceed 64 KiB".into(),
            });
        }
        header_end = find_header_end(&raw);
    }

    let Some(end_idx) = header_end else {
        return Err(ClusterError::Protocol {
            message: "incomplete HTTP CAS response headers".into(),
        });
    };

    let head_str = std::str::from_utf8(&raw[..end_idx]).map_err(|_| ClusterError::Protocol {
        message: "non-UTF-8 HTTP CAS response headers".into(),
    })?;

    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().ok_or_else(|| ClusterError::Protocol {
        message: "missing HTTP status line".into(),
    })?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| ClusterError::Protocol {
            message: format!("malformed HTTP status line `{status_line}`"),
        })?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key == "content-length" {
                content_length = val.parse::<usize>().ok();
            } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    if method == "HEAD" || status == 204 || status == 304 {
        return Ok(HttpResponse {
            status,
            body: Vec::new(),
        });
    }

    let mut tail = raw[end_idx + 4..].to_vec();

    if let Some(len) = content_length {
        if len > MAX_FRAME_BYTES {
            return Err(ClusterError::Protocol {
                message: format!("HTTP CAS response length {len} exceeds MAX_FRAME_BYTES"),
            });
        }
        while tail.len() < len {
            let n = stream.read(&mut buf)?;
            if n == 0 {
                return Err(ClusterError::Protocol {
                    message: "truncated HTTP CAS response body".into(),
                });
            }
            tail.extend_from_slice(&buf[..n]);
        }
        tail.truncate(len);
        return Ok(HttpResponse { status, body: tail });
    }

    loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if tail.len().saturating_add(n) > MAX_FRAME_BYTES {
            return Err(ClusterError::Protocol {
                message: "HTTP CAS response exceeds MAX_FRAME_BYTES".into(),
            });
        }
        tail.extend_from_slice(&buf[..n]);
    }

    let decoded = if is_chunked {
        decode_chunked_body(&tail)?
    } else {
        tail
    };

    Ok(HttpResponse {
        status,
        body: decoded,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, ClusterError> {
    let mut out = Vec::new();
    let mut pos = 0usize;

    loop {
        let Some(crlf_rel) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err(ClusterError::Protocol {
                message: "malformed chunked HTTP body".into(),
            });
        };

        let size_line =
            std::str::from_utf8(&raw[pos..pos + crlf_rel]).map_err(|_| ClusterError::Protocol {
                message: "invalid UTF-8 chunked size line".into(),
            })?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len =
            usize::from_str_radix(hex_part, 16).map_err(|_| ClusterError::Protocol {
                message: format!("invalid chunked size `{hex_part}`"),
            })?;

        pos += crlf_rel + 2;
        if chunk_len == 0 {
            break;
        }

        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| ClusterError::Protocol {
                message: "chunked body overflow".into(),
            })?;
        if end + 2 > raw.len() {
            return Err(ClusterError::Protocol {
                message: "truncated chunked HTTP payload".into(),
            });
        }

        out.extend_from_slice(&raw[pos..end]);
        pos = end + 2;
    }

    Ok(out)
}
