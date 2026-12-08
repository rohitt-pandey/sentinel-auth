"""Generate ECDSA (ES256) or RSA (RS256) keypairs and HMAC secret for SentinelAuth."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa


def generate_keys(
    output_dir: Path,
    algorithm: str = "ES256",
    overwrite: bool = False,
) -> tuple[Path, Path, str]:
    """Generate asymmetric signing keys and a 256-bit HMAC secret."""
    output_dir.mkdir(parents=True, exist_ok=True)
    priv_path = output_dir / "private_key.pem"
    pub_path = output_dir / "public_key.pem"

    if not overwrite and (priv_path.exists() or pub_path.exists()):
        raise FileExistsError(
            f"Keys already exist in {output_dir}. Pass --overwrite to replace them."
        )

    if algorithm == "ES256":
        private_key = ec.generate_private_key(ec.SECP256R1())
    elif algorithm == "RS256":
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Use ES256 or RS256.")

    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    priv_path.write_bytes(priv_pem)
    pub_path.write_bytes(pub_pem)
    hmac_secret = secrets.token_hex(32)
    return priv_path, pub_path, hmac_secret


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SentinelAuth signing keys & HMAC secret."
    )
    parser.add_argument("--out", type=Path, default=Path("keys"), help="Output directory")
    parser.add_argument(
        "--alg",
        choices=["ES256", "RS256"],
        default="ES256",
        help="Signature algorithm",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing keys")
    args = parser.parse_args()

    priv_path, pub_path, hmac_secret = generate_keys(
        output_dir=args.out,
        algorithm=args.alg,
        overwrite=args.overwrite,
    )
    print(f"Generated {args.alg} keypair:")
    print(f"  Private key: {priv_path}")
    print(f"  Public key:  {pub_path}")
    print("\nAdd the following to your .env file:")
    print(f"AUTH_SIGNATURE_ALGORITHM={args.alg}")
    print(f"AUTH_PUBLIC_KEY_PATH={pub_path.as_posix()}")
    print(f"HMAC_SECRET_KEY={hmac_secret}")


if __name__ == "__main__":
    main()
