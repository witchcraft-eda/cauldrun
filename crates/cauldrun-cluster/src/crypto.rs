//! Audited RustCrypto `ChaCha20-Poly1305` AEAD (RFC 8439), FIPS 180-4 `HMAC-SHA256` /
//! `HKDF-SHA256`, OS CSPRNG key/nonce generation, zeroizing key material ([`EnvelopeKey`]),
//! and client-side envelope encryption ([`EncryptedEnvelope`]).
//!
//! Strictly `#![forbid(unsafe_code)]`. Storage backends holding an [`EncryptedEnvelope`] see
//! only authenticated `ChaCha20-Poly1305` ciphertext; only workers possessing an authorized
//! trust-zone Key Encryption Key (`KEK`) can unwrap the per-blob Data Encryption Key (`DEK`).
#![forbid(unsafe_code)]

use crate::{BlobDigest, ClusterError};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use zeroize::{Zeroize, ZeroizeOnDrop};

const ENVELOPE_MAGIC: &[u8; 4] = b"CENV";
const ENVELOPE_VERSION: u8 = 2;
const AEAD_TAG_LEN: usize = 16;
const MAX_WRAPPED_ZONES: usize = 1024;

/// Symmetric 256-bit key used as either a per-blob Data Encryption Key (`DEK`), a trust-zone
/// Key Encryption Key (`KEK`), or a SPAKE2 session key.
///
/// Key material is automatically wiped from memory on drop via `ZeroizeOnDrop`.
#[derive(Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct EnvelopeKey([u8; 32]);

impl EnvelopeKey {
    /// Wrap raw 32-byte key material.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Generate a fresh cryptographically random 256-bit key from the OS CSPRNG.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if the OS CSPRNG fails.
    pub fn generate() -> Result<Self, ClusterError> {
        Ok(Self(random_bytes_32()?))
    }

    /// Deterministically derive a 256-bit key from `secret` and domain-separation `context`
    /// via HKDF-SHA256.
    pub fn derive_from_secret(secret: &[u8], context: &[u8]) -> Self {
        let prk = hkdf_sha256_extract(b"cauldrun-envelope-salt-v2", secret);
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

/// Fill `dest` with cryptographically secure random bytes from the OS CSPRNG.
///
/// # Errors
///
/// Returns [`ClusterError::Crypto`] if the OS CSPRNG fails.
pub fn fill_random(dest: &mut [u8]) -> Result<(), ClusterError> {
    getrandom::fill(dest).map_err(|err| ClusterError::Crypto {
        message: format!("OS CSPRNG failure: {err}"),
    })
}

/// Generate a fresh 96-bit AEAD nonce from the OS CSPRNG.
///
/// # Errors
///
/// Returns [`ClusterError::Crypto`] if the OS CSPRNG fails.
pub fn random_nonce() -> Result<[u8; 12], ClusterError> {
    let mut nonce = [0u8; 12];
    fill_random(&mut nonce)?;
    Ok(nonce)
}

/// Generate 32 fresh cryptographically random bytes from the OS CSPRNG.
///
/// # Errors
///
/// Returns [`ClusterError::Crypto`] if the OS CSPRNG fails.
pub fn random_bytes_32() -> Result<[u8; 32], ClusterError> {
    let mut bytes = [0u8; 32];
    fill_random(&mut bytes)?;
    Ok(bytes)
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

/// Seal `plaintext` with audited `ChaCha20-Poly1305` AEAD under `key`, `nonce`, and `aad`,
/// returning `ciphertext || 16-byte Poly1305 tag`.
///
/// # Errors
///
/// Returns [`ClusterError::Crypto`] if AEAD encryption fails.
pub fn aead_seal(
    key: &EnvelopeKey,
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, ClusterError> {
    let key_arr = Key::from(*key.as_bytes());
    let cipher = ChaCha20Poly1305::new(&key_arr);
    let nonce = Nonce::from(*nonce);

    cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| ClusterError::Crypto {
            message: "ChaCha20-Poly1305 encryption failed".into(),
        })
}

/// Verify and decrypt `ciphertext_and_tag` with audited `ChaCha20-Poly1305` AEAD under `key`,
/// `nonce`, and `aad`.
///
/// # Errors
///
/// Returns [`ClusterError::EnvelopeAuthFailed`] if authentication fails or the buffer is truncated.
pub fn aead_open(
    key: &EnvelopeKey,
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
) -> Result<Vec<u8>, ClusterError> {
    if ciphertext_and_tag.len() < AEAD_TAG_LEN {
        return Err(ClusterError::EnvelopeAuthFailed);
    }

    let key_arr = Key::from(*key.as_bytes());
    let cipher = ChaCha20Poly1305::new(&key_arr);
    let nonce = Nonce::from(*nonce);

    cipher
        .decrypt(
            &nonce,
            Payload {
                msg: ciphertext_and_tag,
                aad,
            },
        )
        .map_err(|_| ClusterError::EnvelopeAuthFailed)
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

    let result = *BlobDigest::compute(&outer_in).as_bytes();
    key_block.zeroize();
    ipad.zeroize();
    opad.zeroize();
    result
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

    prev_buf.zeroize();
}

/// Per-trust-zone `ChaCha20-Poly1305` wrapped Data Encryption Key entry stored inside an
/// [`EncryptedEnvelope`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrappedZoneKey {
    /// Authorized trust-zone label permitted to unwrap this DEK.
    pub zone: String,
    /// Unique 96-bit AEAD nonce used for key wrapping.
    pub wrap_nonce: [u8; 12],
    /// `ChaCha20-Poly1305` encrypted 32-byte DEK bytes.
    pub wrapped_dek: [u8; 32],
    /// 128-bit Poly1305 authentication tag over `(zone, wrap_nonce, wrapped_dek)`.
    pub wrap_tag: [u8; AEAD_TAG_LEN],
}

/// Audited client-side `ChaCha20-Poly1305` AEAD encrypted blob envelope carrying one
/// [`WrappedZoneKey`] per authorized trust zone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncryptedEnvelope {
    /// Plaintext SHA-256 content digest bound into AEAD AAD and verified after decryption.
    pub plaintext_digest: BlobDigest,
    /// Unique 96-bit `ChaCha20-Poly1305` payload nonce.
    pub nonce: [u8; 12],
    /// Associated authenticated data (e.g. serialized policy hash or artifact metadata).
    pub aad: Vec<u8>,
    /// Encrypted payload bytes (`ChaCha20` ciphertext, same length as plaintext).
    pub ciphertext: Vec<u8>,
    /// 128-bit Poly1305 authentication tag over `(plaintext_digest, aad, ciphertext)`.
    pub auth_tag: [u8; AEAD_TAG_LEN],
    /// Per-zone AEAD-wrapped DEKs for each authorized trust zone.
    pub wrapped_keys: Vec<WrappedZoneKey>,
}

impl EncryptedEnvelope {
    /// Seal `plaintext` under `dek` and `nonce` using audited `ChaCha20-Poly1305` AEAD,
    /// authenticating `(plaintext_digest, aad)` and wrapping `dek` for every `(zone, kek)` pair
    /// in `authorized_zones`.
    pub fn seal(
        plaintext: &[u8],
        aad: &[u8],
        dek: &EnvelopeKey,
        nonce: [u8; 12],
        authorized_zones: &[(&str, &EnvelopeKey)],
    ) -> Self {
        let plaintext_digest = BlobDigest::compute(plaintext);
        let payload_aad = build_payload_aad(plaintext_digest, aad);

        let sealed = aead_seal(dek, &nonce, &payload_aad, plaintext)
            .expect("ChaCha20-Poly1305 payload encryption does not fail for valid inputs");
        let split_at = sealed.len() - AEAD_TAG_LEN;
        let ciphertext = sealed[..split_at].to_vec();
        let mut auth_tag = [0u8; AEAD_TAG_LEN];
        auth_tag.copy_from_slice(&sealed[split_at..]);

        let mut wrapped_keys = Vec::with_capacity(authorized_zones.len());

        for (idx, &(zone, kek)) in authorized_zones.iter().enumerate() {
            let wrap_nonce = derive_wrap_nonce(&nonce, idx as u32);
            let wrap_aad = build_wrap_aad(zone);

            let wrapped_sealed = aead_seal(kek, &wrap_nonce, &wrap_aad, dek.as_bytes())
                .expect("ChaCha20-Poly1305 DEK wrap does not fail for 32-byte key");

            let mut wrapped_dek = [0u8; 32];
            let mut wrap_tag = [0u8; AEAD_TAG_LEN];
            wrapped_dek.copy_from_slice(&wrapped_sealed[..32]);
            wrap_tag.copy_from_slice(&wrapped_sealed[32..32 + AEAD_TAG_LEN]);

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
            auth_tag,
            wrapped_keys,
        }
    }

    /// Seal `plaintext` with a freshly generated CSPRNG DEK and nonce.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if the OS CSPRNG fails.
    pub fn seal_random(
        plaintext: &[u8],
        aad: &[u8],
        authorized_zones: &[(&str, &EnvelopeKey)],
    ) -> Result<Self, ClusterError> {
        let dek = EnvelopeKey::generate()?;
        let nonce = random_nonce()?;

        Ok(Self::seal(plaintext, aad, &dek, nonce, authorized_zones))
    }

    /// Unwrap the DEK using `(zone, kek)`, verify Poly1305 tags, decrypt, and verify the
    /// recovered plaintext matches [`Self::plaintext_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::UnauthorizedTrustZone`] if `zone` is not listed in
    /// [`Self::wrapped_keys`], or [`ClusterError::EnvelopeAuthFailed`] if any AEAD tag or
    /// plaintext digest verification fails.
    pub fn open(&self, zone: &str, kek: &EnvelopeKey) -> Result<Vec<u8>, ClusterError> {
        let wrapped = self
            .wrapped_keys
            .iter()
            .find(|w| w.zone == zone)
            .ok_or_else(|| ClusterError::UnauthorizedTrustZone {
                zone: zone.to_owned(),
            })?;

        let wrap_aad = build_wrap_aad(&wrapped.zone);
        let mut wrapped_ct_tag = [0u8; 32 + AEAD_TAG_LEN];
        wrapped_ct_tag[..32].copy_from_slice(&wrapped.wrapped_dek);
        wrapped_ct_tag[32..].copy_from_slice(&wrapped.wrap_tag);

        let mut dek_vec = aead_open(kek, &wrapped.wrap_nonce, &wrap_aad, &wrapped_ct_tag)?;
        if dek_vec.len() != 32 {
            dek_vec.zeroize();
            return Err(ClusterError::EnvelopeAuthFailed);
        }

        let mut dek_bytes = [0u8; 32];
        dek_bytes.copy_from_slice(&dek_vec);
        dek_vec.zeroize();
        let dek = EnvelopeKey::from_bytes(dek_bytes);
        dek_bytes.zeroize();

        let payload_aad = build_payload_aad(self.plaintext_digest, &self.aad);
        let mut ct_tag = Vec::with_capacity(self.ciphertext.len() + AEAD_TAG_LEN);
        ct_tag.extend_from_slice(&self.ciphertext);
        ct_tag.extend_from_slice(&self.auth_tag);

        let plaintext = aead_open(&dek, &self.nonce, &payload_aad, &ct_tag)?;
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
        buf.extend_from_slice(&self.auth_tag);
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
    /// Returns [`ClusterError::Protocol`] if the header magic/version is invalid, truncated,
    /// exceeds wrapped-zone limits, or contains trailing bytes.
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

            let slice = &bytes[*pos..end];
            *pos = end;
            Ok(slice)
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

        let mut auth_tag = [0u8; AEAD_TAG_LEN];
        auth_tag.copy_from_slice(take(&mut pos, AEAD_TAG_LEN)?);

        let wk_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        if wk_count > MAX_WRAPPED_ZONES {
            return Err(ClusterError::Protocol {
                message: format!("wrapped zone count {wk_count} exceeds limit {MAX_WRAPPED_ZONES}"),
            });
        }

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

            let mut wrap_tag = [0u8; AEAD_TAG_LEN];
            wrap_tag.copy_from_slice(take(&mut pos, AEAD_TAG_LEN)?);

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
            auth_tag,
            wrapped_keys,
        })
    }
}

fn derive_wrap_nonce(base_nonce: &[u8; 12], zone_idx: u32) -> [u8; 12] {
    let mut wrap_nonce = *base_nonce;
    let idx_bytes = zone_idx.to_le_bytes();

    wrap_nonce[0] ^= 0xA5;
    wrap_nonce[8] ^= idx_bytes[0];
    wrap_nonce[9] ^= idx_bytes[1];
    wrap_nonce[10] ^= idx_bytes[2];
    wrap_nonce[11] ^= idx_bytes[3];

    wrap_nonce
}

fn build_payload_aad(plaintext_digest: BlobDigest, aad: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + 32 + 8 + aad.len());
    out.extend_from_slice(b"cauldrun-aead-payload-v2:");
    out.extend_from_slice(plaintext_digest.as_bytes());
    out.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    out.extend_from_slice(aad);
    out
}

fn build_wrap_aad(zone: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + zone.len());
    out.extend_from_slice(b"cauldrun-aead-wrap-v2:");
    out.extend_from_slice(zone.as_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn hmac_and_hkdf_match_rfc4231_and_rfc5869_test_vectors() {
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            to_hex(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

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
    fn chacha20poly1305_envelope_seals_opens_and_rejects_tampering_or_wrong_zone() {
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

        assert!(matches!(
            decoded.open("cloud-spot", &kek_other),
            Err(ClusterError::UnauthorizedTrustZone { .. })
        ));

        assert!(matches!(
            decoded.open("personal", &kek_other),
            Err(ClusterError::EnvelopeAuthFailed)
        ));

        // Flipping 1 bit in ciphertext fails Poly1305 verification.
        let mut tampered_ct = decoded.clone();
        tampered_ct.ciphertext[0] ^= 0x01;
        assert!(matches!(
            tampered_ct.open("personal", &kek_personal),
            Err(ClusterError::EnvelopeAuthFailed)
        ));

        // Flipping 1 bit in AAD fails Poly1305 verification.
        let mut tampered_aad = decoded.clone();
        tampered_aad.aad[0] ^= 0x01;
        assert!(matches!(
            tampered_aad.open("personal", &kek_personal),
            Err(ClusterError::EnvelopeAuthFailed)
        ));

        // Flipping 1 bit in wrapped DEK fails Poly1305 key-unwrap verification.
        let mut tampered_wrap = decoded;
        tampered_wrap.wrapped_keys[0].wrapped_dek[0] ^= 0x01;
        assert!(matches!(
            tampered_wrap.open("personal", &kek_personal),
            Err(ClusterError::EnvelopeAuthFailed)
        ));
    }

    #[test]
    fn random_envelope_seal_uses_csprng_and_roundtrips() {
        let kek = EnvelopeKey::generate().expect("generate KEK");
        let env = EncryptedEnvelope::seal_random(b"secret-netlist", b"aad", &[("personal", &kek)])
            .expect("seal random");

        let plain = env.open("personal", &kek).expect("open random envelope");
        assert_eq!(plain, b"secret-netlist");
    }
}
