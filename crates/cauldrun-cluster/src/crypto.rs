//! Pure-Rust FIPS 180-4 SHA-256 keyed authentication (`HMAC-SHA256`, `HKDF-SHA256`) and
//! client-side Encrypt-then-MAC envelope encryption (`EncryptedEnvelope`, `EnvelopeKey`).
//!
//! Zero external cryptographic crates and strictly `#![forbid(unsafe_code)]`. Storage backends
//! holding an [`EncryptedEnvelope`] see only authenticated ciphertext; only workers possessing
//! an authorized trust-zone Key Encryption Key (`KEK`) can unwrap the per-blob Data Encryption
//! Key (`DEK`).
#![forbid(unsafe_code)]

use crate::{BlobDigest, ClusterError};

const ENVELOPE_MAGIC: &[u8; 4] = b"CENV";
const ENVELOPE_VERSION: u8 = 1;

/// Symmetric 256-bit key used as either a per-blob Data Encryption Key (`DEK`) or a trust-zone
/// Key Encryption Key (`KEK`).
#[derive(Clone, PartialEq, Eq)]
pub struct EnvelopeKey([u8; 32]);

impl EnvelopeKey {
    /// Wrap raw 32-byte key material.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Deterministically derive a 256-bit key from `secret` and domain-separation `context`
    /// via HKDF-SHA256.
    pub fn derive_from_secret(secret: &[u8], context: &[u8]) -> Self {
        let prk = hkdf_sha256_extract(b"cauldrun-envelope-salt-v1", secret);
        let mut out = [0u8; 32];
        hkdf_sha256_expand(&prk, context, &mut out);
        Self(out)
    }

    /// Borrow the raw 32-byte key.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Debug for EnvelopeKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EnvelopeKey([REDACTED])")
    }
}

/// Constant-time 32-byte comparison preventing timing side-channels on MAC/tag checks.
#[inline]
pub fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Compute RFC 2104 `HMAC-SHA256(key, data)`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = BlobDigest::compute(key);
        key_block[..32].copy_from_slice(hashed.as_bytes());
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner_in = Vec::with_capacity(64 + data.len());
    inner_in.extend_from_slice(&ipad);
    inner_in.extend_from_slice(data);
    let inner_digest = BlobDigest::compute(&inner_in);

    let mut outer_in = [0u8; 96];
    outer_in[..64].copy_from_slice(&opad);
    outer_in[64..].copy_from_slice(inner_digest.as_bytes());
    *BlobDigest::compute(&outer_in).as_bytes()
}

/// RFC 5869 `HKDF-Extract(salt, ikm) -> PRK`.
pub fn hkdf_sha256_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    let effective_salt: &[u8] = if salt.is_empty() { &[0u8; 32] } else { salt };
    hmac_sha256(effective_salt, ikm)
}

/// RFC 5869 `HKDF-Expand(prk, info, L)` filling `out`.
pub fn hkdf_sha256_expand(prk: &[u8; 32], info: &[u8], out: &mut [u8]) {
    let mut prev_buf = [0u8; 32];
    let mut prev_len = 0usize;
    let mut counter: u8 = 1;
    let mut written = 0usize;

    while written < out.len() {
        let mut msg = Vec::with_capacity(prev_len + info.len() + 1);
        msg.extend_from_slice(&prev_buf[..prev_len]);
        msg.extend_from_slice(info);
        msg.push(counter);

        prev_buf = hmac_sha256(prk, &msg);
        prev_len = 32;

        let take = (out.len() - written).min(32);
        out[written..written + take].copy_from_slice(&prev_buf[..take]);
        written += take;
        counter = counter.wrapping_add(1);
    }
}

fn sha256_ctr_xor(enc_key: &[u8; 32], nonce: &[u8; 12], input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    let mut block_idx: u32 = 0;

    for (chunk_in, chunk_out) in input.chunks(32).zip(out.chunks_mut(32)) {
        let mut ctr_input = [0u8; 16];
        ctr_input[..12].copy_from_slice(nonce);
        ctr_input[12..16].copy_from_slice(&block_idx.to_be_bytes());

        let keystream = hmac_sha256(enc_key, &ctr_input);
        for (dst, (&src, &ks)) in chunk_out
            .iter_mut()
            .zip(chunk_in.iter().zip(keystream.iter()))
        {
            *dst = src ^ ks;
        }

        block_idx = block_idx.wrapping_add(1);
    }

    out
}

fn derive_enc_mac_keys(key: &EnvelopeKey, domain: &[u8]) -> ([u8; 32], [u8; 32]) {
    let prk = hkdf_sha256_extract(domain, key.as_bytes());
    let mut material = [0u8; 64];
    hkdf_sha256_expand(&prk, b"enc+mac", &mut material);

    let mut enc = [0u8; 32];
    let mut mac = [0u8; 32];
    enc.copy_from_slice(&material[..32]);
    mac.copy_from_slice(&material[32..64]);
    (enc, mac)
}

/// Per-trust-zone wrapped Data Encryption Key entry stored inside an [`EncryptedEnvelope`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrappedZoneKey {
    /// Authorized trust-zone label permitted to unwrap this DEK.
    pub zone: String,
    /// Nonce used for key wrapping.
    pub wrap_nonce: [u8; 12],
    /// Encrypted 32-byte DEK bytes.
    pub wrapped_dek: [u8; 32],
    /// Encrypt-then-MAC tag authenticating `(zone, wrap_nonce, wrapped_dek)`.
    pub wrap_tag: [u8; 32],
}

/// Authenticated client-side encrypted blob envelope (`SHA-256-CTR` + `HMAC-SHA256` Encrypt-then-MAC)
/// carrying one [`WrappedZoneKey`] per authorized trust zone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncryptedEnvelope {
    /// Plaintext SHA-256 content digest verified after decryption.
    pub plaintext_digest: BlobDigest,
    /// Unique 96-bit encryption nonce.
    pub nonce: [u8; 12],
    /// Associated authenticated data (for example serialized policy hash / artifact metadata).
    pub aad: Vec<u8>,
    /// Encrypted payload bytes.
    pub ciphertext: Vec<u8>,
    /// Encrypt-then-MAC tag over `(plaintext_digest, nonce, aad, ciphertext)`.
    pub mac_tag: [u8; 32],
    /// Wrapped DEKs for each authorized trust zone.
    pub wrapped_keys: Vec<WrappedZoneKey>,
}

impl EncryptedEnvelope {
    /// Seal `plaintext` under `dek` and `nonce`, authenticating `aad` and wrapping `dek` for every
    /// `(zone, kek)` pair in `authorized_zones`.
    pub fn seal(
        plaintext: &[u8],
        aad: &[u8],
        dek: &EnvelopeKey,
        nonce: [u8; 12],
        authorized_zones: &[(&str, &EnvelopeKey)],
    ) -> Self {
        let plaintext_digest = BlobDigest::compute(plaintext);
        let (enc_key, mac_key) = derive_enc_mac_keys(dek, b"cauldrun-envelope-data-v1");
        let ciphertext = sha256_ctr_xor(&enc_key, &nonce, plaintext);
        let mac_tag = compute_payload_mac(&mac_key, plaintext_digest, &nonce, aad, &ciphertext);

        let mut wrapped_keys = Vec::with_capacity(authorized_zones.len());
        for (idx, &(zone, kek)) in authorized_zones.iter().enumerate() {
            let mut wrap_nonce = nonce;
            let salt_bytes = (idx as u32).to_le_bytes();
            wrap_nonce[8] ^= salt_bytes[0];
            wrap_nonce[9] ^= salt_bytes[1];
            wrap_nonce[10] ^= salt_bytes[2];
            wrap_nonce[11] ^= salt_bytes[3];

            let (k_enc, k_mac) = derive_enc_mac_keys(kek, b"cauldrun-envelope-wrap-v1");
            let wrapped_vec = sha256_ctr_xor(&k_enc, &wrap_nonce, dek.as_bytes());
            let mut wrapped_dek = [0u8; 32];
            wrapped_dek.copy_from_slice(&wrapped_vec);

            let wrap_tag = compute_wrap_mac(&k_mac, zone, &wrap_nonce, &wrapped_dek);
            wrapped_keys.push(WrappedZoneKey {
                zone: zone.to_owned(),
                wrap_nonce,
                wrapped_dek,
                wrap_tag,
            });
        }

        Self {
            plaintext_digest,
            nonce,
            aad: aad.to_vec(),
            ciphertext,
            mac_tag,
            wrapped_keys,
        }
    }

    /// Unwrap the DEK using `(zone, kek)`, verify all MAC tags in constant time, decrypt, and
    /// verify the plaintext matches [`Self::plaintext_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::UnauthorizedTrustZone`] if `zone` is not listed in
    /// [`Self::wrapped_keys`], or [`ClusterError::EnvelopeAuthFailed`] if any key wrap tag,
    /// payload MAC tag, or plaintext digest verification fails.
    pub fn open(&self, zone: &str, kek: &EnvelopeKey) -> Result<Vec<u8>, ClusterError> {
        let wrapped = self
            .wrapped_keys
            .iter()
            .find(|w| w.zone == zone)
            .ok_or_else(|| ClusterError::UnauthorizedTrustZone {
                zone: zone.to_owned(),
            })?;

        let (k_enc, k_mac) = derive_enc_mac_keys(kek, b"cauldrun-envelope-wrap-v1");
        let expected_wrap_tag = compute_wrap_mac(
            &k_mac,
            &wrapped.zone,
            &wrapped.wrap_nonce,
            &wrapped.wrapped_dek,
        );
        if !constant_time_eq(&expected_wrap_tag, &wrapped.wrap_tag) {
            return Err(ClusterError::EnvelopeAuthFailed);
        }

        let dek_vec = sha256_ctr_xor(&k_enc, &wrapped.wrap_nonce, &wrapped.wrapped_dek);
        let mut dek_bytes = [0u8; 32];
        dek_bytes.copy_from_slice(&dek_vec);
        let dek = EnvelopeKey::from_bytes(dek_bytes);

        let (enc_key, mac_key) = derive_enc_mac_keys(&dek, b"cauldrun-envelope-data-v1");
        let expected_mac = compute_payload_mac(
            &mac_key,
            self.plaintext_digest,
            &self.nonce,
            &self.aad,
            &self.ciphertext,
        );
        if !constant_time_eq(&expected_mac, &self.mac_tag) {
            return Err(ClusterError::EnvelopeAuthFailed);
        }

        let plaintext = sha256_ctr_xor(&enc_key, &self.nonce, &self.ciphertext);
        if BlobDigest::compute(&plaintext) != self.plaintext_digest {
            return Err(ClusterError::EnvelopeAuthFailed);
        }

        Ok(plaintext)
    }

    /// Encode this envelope into a self-contained binary byte buffer suitable for storage in any
    /// content-addressed store or object bucket.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(128 + self.aad.len() + self.ciphertext.len());
        buf.extend_from_slice(ENVELOPE_MAGIC);
        buf.push(ENVELOPE_VERSION);
        buf.extend_from_slice(self.plaintext_digest.as_bytes());
        buf.extend_from_slice(&self.nonce);
        buf.extend_from_slice(&(self.aad.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.aad);
        buf.extend_from_slice(&(self.ciphertext.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.ciphertext);
        buf.extend_from_slice(&self.mac_tag);
        buf.extend_from_slice(&(self.wrapped_keys.len() as u32).to_le_bytes());

        for wk in &self.wrapped_keys {
            let z = wk.zone.as_bytes();
            buf.extend_from_slice(&(z.len() as u32).to_le_bytes());
            buf.extend_from_slice(z);
            buf.extend_from_slice(&wk.wrap_nonce);
            buf.extend_from_slice(&wk.wrapped_dek);
            buf.extend_from_slice(&wk.wrap_tag);
        }

        buf
    }

    /// Decode an [`EncryptedEnvelope`] previously produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the header magic/version is invalid or truncated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], ClusterError> {
            let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
                message: "envelope cursor overflow".into(),
            })?;
            if end > bytes.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated encrypted envelope".into(),
                });
            }
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };

        if take(&mut pos, 4)? != ENVELOPE_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid encrypted envelope magic".into(),
            });
        }
        if take(&mut pos, 1)?[0] != ENVELOPE_VERSION {
            return Err(ClusterError::Protocol {
                message: "unsupported encrypted envelope version".into(),
            });
        }

        let mut digest_bytes = [0u8; 32];
        digest_bytes.copy_from_slice(take(&mut pos, 32)?);
        let plaintext_digest = BlobDigest::from_bytes(digest_bytes);

        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(take(&mut pos, 12)?);

        let aad_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let aad = take(&mut pos, aad_len)?.to_vec();

        let ct_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let ciphertext = take(&mut pos, ct_len)?.to_vec();

        let mut mac_tag = [0u8; 32];
        mac_tag.copy_from_slice(take(&mut pos, 32)?);

        let wk_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut wrapped_keys = Vec::with_capacity(wk_count.min(64));

        for _ in 0..wk_count {
            let z_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            let zone = String::from_utf8(take(&mut pos, z_len)?.to_vec()).map_err(|_| {
                ClusterError::Protocol {
                    message: "invalid UTF-8 zone name in envelope".into(),
                }
            })?;

            let mut wrap_nonce = [0u8; 12];
            wrap_nonce.copy_from_slice(take(&mut pos, 12)?);

            let mut wrapped_dek = [0u8; 32];
            wrapped_dek.copy_from_slice(take(&mut pos, 32)?);

            let mut wrap_tag = [0u8; 32];
            wrap_tag.copy_from_slice(take(&mut pos, 32)?);

            wrapped_keys.push(WrappedZoneKey {
                zone,
                wrap_nonce,
                wrapped_dek,
                wrap_tag,
            });
        }

        if pos != bytes.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in encrypted envelope".into(),
            });
        }

        Ok(Self {
            plaintext_digest,
            nonce,
            aad,
            ciphertext,
            mac_tag,
            wrapped_keys,
        })
    }
}

fn compute_payload_mac(
    mac_key: &[u8; 32],
    plaintext_digest: BlobDigest,
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
) -> [u8; 32] {
    let mut mac_in = Vec::with_capacity(52 + aad.len() + ciphertext.len());
    mac_in.extend_from_slice(plaintext_digest.as_bytes());
    mac_in.extend_from_slice(nonce);
    mac_in.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_in.extend_from_slice(aad);
    mac_in.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    mac_in.extend_from_slice(ciphertext);
    hmac_sha256(mac_key, &mac_in)
}

fn compute_wrap_mac(
    mac_key: &[u8; 32],
    zone: &str,
    wrap_nonce: &[u8; 12],
    wrapped_dek: &[u8; 32],
) -> [u8; 32] {
    let z = zone.as_bytes();
    let mut mac_in = Vec::with_capacity(8 + z.len() + 12 + 32);
    mac_in.extend_from_slice(&(z.len() as u64).to_le_bytes());
    mac_in.extend_from_slice(z);
    mac_in.extend_from_slice(wrap_nonce);
    mac_in.extend_from_slice(wrapped_dek);
    hmac_sha256(mac_key, &mac_in)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn hmac_and_hkdf_match_rfc4231_and_rfc5869_test_vectors() {
        // RFC 4231 Test Case 2 ("Jefe" / "what do ya want for nothing?")
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            to_hex(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 5869 Test Case 1
        let ikm = [0x0bu8; 22];
        let salt: [u8; 13] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
        ];
        let info: [u8; 10] = [0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9];
        let prk = hkdf_sha256_extract(&salt, &ikm);
        assert_eq!(
            to_hex(&prk),
            "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
        );

        let mut okm = [0u8; 42];
        hkdf_sha256_expand(&prk, &info, &mut okm);
        assert_eq!(
            to_hex(&okm),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
        );
    }

    #[test]
    fn encrypted_envelope_seals_opens_and_rejects_tampering_or_wrong_zone() {
        let dek = EnvelopeKey::derive_from_secret(b"blob-dek-seed", b"dek-1");
        let kek_personal = EnvelopeKey::derive_from_secret(b"personal-secret", b"zone:personal");
        let kek_other = EnvelopeKey::derive_from_secret(b"other-secret", b"zone:untrusted");
        let plaintext = b"confidential-foundry-pdk-model-card-bsimcmg-v111";
        let aad = b"policy:sha256=deadbeef";
        let nonce = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

        let env =
            EncryptedEnvelope::seal(plaintext, aad, &dek, nonce, &[("personal", &kek_personal)]);
        assert_ne!(env.ciphertext.as_slice(), plaintext.as_slice());

        let encoded = env.to_bytes();
        let decoded = EncryptedEnvelope::from_bytes(&encoded).expect("decode envelope");
        assert_eq!(decoded, env);

        let recovered = decoded
            .open("personal", &kek_personal)
            .expect("authorized zone unwraps envelope");
        assert_eq!(recovered.as_slice(), plaintext);

        // Unauthorized zone is rejected.
        assert!(matches!(
            decoded.open("cloud-spot", &kek_other),
            Err(ClusterError::UnauthorizedTrustZone { .. })
        ));

        // Wrong KEK for an authorized zone name fails authentication.
        assert!(matches!(
            decoded.open("personal", &kek_other),
            Err(ClusterError::EnvelopeAuthFailed)
        ));

        // Flipping 1 bit in ciphertext fails MAC verification before decryption.
        let mut tampered = decoded;
        tampered.ciphertext[0] ^= 0x01;
        assert!(matches!(
            tampered.open("personal", &kek_personal),
            Err(ClusterError::EnvelopeAuthFailed)
        ));
    }
}
