"""Versioned AES-GCM/ECDH cryptography for the Fog-Cloud-Edge simulation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


KEY_VERSION = "v1"
POLICY_BY_CLASS = {0: "STD-01", 1: "HYB-02"}
POLICY_CODES = frozenset(POLICY_BY_CLASS.values())
_KEY_INFO_PREFIX = b"fog-cloud-record:"


class VersionedKeyVault:
    """Load or create the long-lived secrets used by a Fog node."""

    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory) if directory else Path(__file__).resolve().parent / "key_vault"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.AES_MASTER_KEYS: dict[str, bytes] = {}
        self.ECC_KEY_PAIRS: dict[
            str, tuple[ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey]
        ] = {}
        self.HMAC_INDEX_KEYS: dict[str, bytes] = {}
        self._load_or_create(KEY_VERSION)

    @property
    def HMAC_INDEX_KEY(self) -> bytes:
        return self.HMAC_INDEX_KEYS[KEY_VERSION]

    def _atomic_write(self, path: Path, data: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            with temporary.open("xb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_or_create(self, version: str) -> None:
        symmetric_path = self.directory / f"{version}_symmetric_keys.json"
        private_path = self.directory / f"{version}_ecc_private.pem"
        public_path = self.directory / f"{version}_ecc_public.pem"

        if symmetric_path.exists():
            contents = json.loads(symmetric_path.read_text(encoding="utf-8"))
            aes_key = bytes.fromhex(contents["aes_master_key"])
            hmac_key = bytes.fromhex(contents["hmac_index_key"])
            if len(aes_key) != 32 or len(hmac_key) != 32:
                raise ValueError(f"Invalid symmetric key length in {symmetric_path}")
        else:
            aes_key = secrets.token_bytes(32)
            hmac_key = secrets.token_bytes(32)
            self._atomic_write(
                symmetric_path,
                json.dumps(
                    {
                        "aes_master_key": aes_key.hex(),
                        "hmac_index_key": hmac_key.hex(),
                    },
                    sort_keys=True,
                    indent=2,
                ).encode("utf-8"),
            )

        if private_path.exists() != public_path.exists():
            raise ValueError(f"Incomplete ECC key pair for {version} in {self.directory}")
        if private_path.exists():
            private_key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
            public_key = serialization.load_pem_public_key(public_path.read_bytes())
            if not isinstance(private_key, ec.EllipticCurvePrivateKey):
                raise ValueError(f"Invalid ECC private key in {private_path}")
            if not isinstance(public_key, ec.EllipticCurvePublicKey):
                raise ValueError(f"Invalid ECC public key in {public_path}")
            if not isinstance(private_key.curve, ec.SECP256R1) or not isinstance(
                public_key.curve, ec.SECP256R1
            ):
                raise ValueError(f"ECC keys for {version} must use SECP256R1")
            if private_key.public_key().public_numbers() != public_key.public_numbers():
                raise ValueError(f"Mismatched ECC key pair for {version}")
        else:
            private_key = ec.generate_private_key(ec.SECP256R1())
            public_key = private_key.public_key()
            self._atomic_write(
                private_path,
                private_key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
            )
            self._atomic_write(
                public_path,
                public_key.public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                ),
            )

        self.AES_MASTER_KEYS[version] = aes_key
        self.HMAC_INDEX_KEYS[version] = hmac_key
        self.ECC_KEY_PAIRS[version] = (private_key, public_key)


class AdaptiveCrypto:
    """Encrypt records using AES-GCM with either HKDF or ephemeral ECDH."""

    def __init__(self, vault: VersionedKeyVault | None = None) -> None:
        self.vault = vault or VersionedKeyVault()

    def anonymize_patient_id(self, patient_id: str, key_version: str = KEY_VERSION) -> str:
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("patient_id must be a non-empty string")
        try:
            index_key = self.vault.HMAC_INDEX_KEYS[key_version]
        except KeyError as error:
            raise ValueError(f"Unknown key version: {key_version}") from error
        return hmac.new(index_key, patient_id.encode("utf-8"), hashlib.sha256).hexdigest()

    @staticmethod
    def _aad(header: dict[str, Any]) -> bytes:
        return json.dumps(
            {name: value for name, value in header.items() if name != "auth_tag"},
            sort_keys=True,
        ).encode("utf-8")

    @staticmethod
    def _derive_key(
        shared_secret: bytes,
        salt: bytes | None,
        policy_code: str,
        key_version: str,
        anon_record_id: str,
    ) -> bytes:
        info = (
            _KEY_INFO_PREFIX
            + policy_code.encode("ascii")
            + b":"
            + key_version.encode("ascii")
            + b":"
            + anon_record_id.encode("ascii")
        )
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            info=info,
        ).derive(shared_secret)

    def encrypt_record(
        self,
        patient_id: str,
        record: Any,
        sensitivity_class: int,
        timestamp_utc: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        started = time.perf_counter()
        if (
            not isinstance(sensitivity_class, int)
            or isinstance(sensitivity_class, bool)
            or sensitivity_class not in POLICY_BY_CLASS
        ):
            raise ValueError("sensitivity_class must be 0 or 1")
        if timestamp_utc is not None and (
            not isinstance(timestamp_utc, int) or isinstance(timestamp_utc, bool)
        ):
            raise ValueError("timestamp_utc must be an integer")
        version = KEY_VERSION
        policy = POLICY_BY_CLASS[sensitivity_class]
        anon_record_id = self.anonymize_patient_id(patient_id, version)
        nonce = secrets.token_bytes(12)
        ephemeral_private_key: ec.EllipticCurvePrivateKey | None = None
        shared_secret: bytearray | None = None

        header: dict[str, Any] = {
            "anon_record_id": anon_record_id,
            "policy_code": policy,
            "key_version": version,
            "timestamp_utc": timestamp_utc if timestamp_utc is not None else int(time.time()),
            "kdf_salt": None,
            "ephemeral_public_key": None,
            "iv_nonce": nonce.hex(),
            "auth_tag": "",
        }

        try:
            if policy == "STD-01":
                salt = secrets.token_bytes(16)
                header["kdf_salt"] = salt.hex()
                key = self._derive_key(
                    self.vault.AES_MASTER_KEYS[version],
                    salt,
                    policy,
                    version,
                    anon_record_id,
                )
            else:
                ephemeral_private_key = ec.generate_private_key(ec.SECP256R1())
                ephemeral_public_key = ephemeral_private_key.public_key()
                header["ephemeral_public_key"] = ephemeral_public_key.public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                ).decode("ascii")
                fog_public_key = self.vault.ECC_KEY_PAIRS[version][1]
                shared_secret = bytearray(
                    ephemeral_private_key.exchange(ec.ECDH(), fog_public_key)
                )
                key = self._derive_key(
                    bytes(shared_secret),
                    None,
                    policy,
                    version,
                    anon_record_id,
                )

            plaintext = json.dumps(
                record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            encrypted = AESGCM(key).encrypt(nonce, plaintext, self._aad(header))
            header["auth_tag"] = encrypted[-16:].hex()
            envelope = {
                "header": header,
                "ciphertext_b64": base64.b64encode(encrypted[:-16]).decode("ascii"),
            }
        finally:
            if shared_secret is not None:
                shared_secret[:] = b"\x00" * len(shared_secret)
            ephemeral_private_key = None

        return envelope, {"encryption_ms": (time.perf_counter() - started) * 1000}

    def decrypt_record(
        self,
        envelope: dict[str, Any],
        expected_patient_id: str | None = None,
    ) -> tuple[Any, dict[str, float]]:
        started = time.perf_counter()
        if not isinstance(envelope, dict) or set(envelope) != {"header", "ciphertext_b64"}:
            raise ValueError("Envelope must contain exactly header and ciphertext_b64")
        header = envelope["header"]
        if not isinstance(header, dict):
            raise ValueError("Envelope header must be a JSON object")
        required = {
            "anon_record_id",
            "policy_code",
            "key_version",
            "timestamp_utc",
            "kdf_salt",
            "ephemeral_public_key",
            "iv_nonce",
            "auth_tag",
        }
        if not required.issubset(header):
            raise ValueError("Envelope header is missing required fields")
        if not isinstance(header["timestamp_utc"], int) or isinstance(
            header["timestamp_utc"], bool
        ):
            raise ValueError("timestamp_utc must be an integer")
        version = header["key_version"]
        if not isinstance(version, str) or version not in self.vault.AES_MASTER_KEYS:
            raise ValueError(f"Unknown key version: {version}")
        if expected_patient_id is not None and not hmac.compare_digest(
            self.anonymize_patient_id(expected_patient_id, version),
            str(header["anon_record_id"]),
        ):
            raise ValueError("The record does not belong to the requested patient_id")

        try:
            nonce = bytes.fromhex(header["iv_nonce"])
            tag = bytes.fromhex(header["auth_tag"])
            ciphertext = base64.b64decode(envelope["ciphertext_b64"], validate=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Envelope contains invalid nonce, tag, or ciphertext encoding") from error
        if len(nonce) != 12 or len(tag) != 16:
            raise ValueError("AES-GCM nonce and tag must be 12 and 16 bytes")

        ephemeral_pem = header["ephemeral_public_key"]
        salt_hex = header["kdf_salt"]
        shared_secret: bytearray | None = None
        if ephemeral_pem is not None:
            if salt_hex is not None or not isinstance(ephemeral_pem, str):
                raise ValueError("HYB-02 headers require an ephemeral key and null kdf_salt")
            try:
                ephemeral_public_key = serialization.load_pem_public_key(
                    ephemeral_pem.encode("ascii")
                )
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid ephemeral public key") from error
            if not isinstance(ephemeral_public_key, ec.EllipticCurvePublicKey) or not isinstance(
                ephemeral_public_key.curve, ec.SECP256R1
            ):
                raise ValueError("Ephemeral public key must use SECP256R1")
            fog_private_key = self.vault.ECC_KEY_PAIRS[version][0]
            shared_secret = bytearray(fog_private_key.exchange(ec.ECDH(), ephemeral_public_key))
            salt = None
        else:
            if not isinstance(salt_hex, str):
                raise ValueError("STD-01 headers require a hexadecimal kdf_salt")
            try:
                salt = bytes.fromhex(salt_hex)
            except ValueError as error:
                raise ValueError("Invalid kdf_salt encoding") from error
            if len(salt) != 16:
                raise ValueError("STD-01 kdf_salt must be 16 bytes")

        try:
            if shared_secret is not None:
                secret = bytes(shared_secret)
            else:
                secret = self.vault.AES_MASTER_KEYS[version]
            key = self._derive_key(
                secret,
                salt,
                str(header["policy_code"]),
                version,
                str(header["anon_record_id"]),
            )
            plaintext = AESGCM(key).decrypt(
                nonce,
                ciphertext + tag,
                self._aad(header),
            )
        finally:
            if shared_secret is not None:
                shared_secret[:] = b"\x00" * len(shared_secret)

        policy = header["policy_code"]
        if policy not in POLICY_CODES:
            raise ValueError(f"Unsupported policy code: {policy}")
        is_hybrid = ephemeral_pem is not None
        if (policy == "HYB-02") != is_hybrid:
            raise ValueError("Policy code does not match the key-agreement fields")
        result = json.loads(plaintext.decode("utf-8"))
        return result, {"decryption_ms": (time.perf_counter() - started) * 1000}


def _self_test() -> None:
    crypto = AdaptiveCrypto()
    patient_id = "self-test-patient"
    record = {"diagnosis": "test", "value": 42}
    for sensitivity_class in (0, 1):
        envelope, encrypt_metrics = crypto.encrypt_record(
            patient_id, record, sensitivity_class
        )
        plaintext, decrypt_metrics = crypto.decrypt_record(envelope, patient_id)
        assert plaintext == record
        print(
            f"class={sensitivity_class} "
            f"encrypt={encrypt_metrics['encryption_ms']:.3f}ms "
            f"decrypt={decrypt_metrics['decryption_ms']:.3f}ms"
        )

        for field, altered in (
            ("timestamp_utc", envelope["header"]["timestamp_utc"] + 1),
            ("policy_code", "HYB-02" if sensitivity_class == 0 else "STD-01"),
        ):
            tampered = json.loads(json.dumps(envelope))
            tampered["header"][field] = altered
            try:
                crypto.decrypt_record(tampered, patient_id)
            except InvalidTag:
                print(f"tamper detected: {field}")
            else:
                raise AssertionError(f"Tampering with {field} was not detected")


if __name__ == "__main__":
    _self_test()
