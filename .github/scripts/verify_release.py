"""Validate explicitly approved, already-built GitHub release distributions."""
import email.parser
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tarfile
import zipfile

REPO = "Abydin/atlas-recall"
MAX_ASSET = 20 * 1024 * 1024
MAX_METADATA = 256 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parameters(tag, commit, wheel_hash, sdist_hash):
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag), "invalid version tag")
    for name, value, length in (
        ("commit", commit, 40), ("wheel", wheel_hash, 64), ("sdist", sdist_hash, 64)
    ):
        require(re.fullmatch(r"[0-9a-f]{" + str(length) + "}", value), "invalid " + name + " digest")
    version = tag[1:]
    return version, {
        f"atlas_recall-{version}-py3-none-any.whl": wheel_hash,
        f"atlas_recall-{version}.tar.gz": sdist_hash,
    }


def validate_release(release, tag, expected):
    require(release["tag_name"] == tag and not release["draft"] and not release["prerelease"],
            "release must be published and match tag")
    assets = release["assets"]
    require(len(assets) == len(expected) and {a["name"] for a in assets} == set(expected), "unexpected release assets")
    for asset in assets:
        require(asset["state"] == "uploaded" and 0 < asset["size"] <= MAX_ASSET,
                "invalid asset size or upload state")
        require(asset["digest"] == "sha256:" + expected[asset["name"]], "release asset digest mismatch")


def validate_metadata(raw, version):
    require(len(raw) <= MAX_METADATA, "oversized metadata")
    message = email.parser.BytesParser().parsebytes(raw)
    require(message.get_all("Name") == ["atlas-recall"] and message.get_all("Version") == [version],
            "distribution name/version mismatch")


def validate_files(path, expected, version):
    require({item.name for item in path.iterdir()} == set(expected), "unexpected downloaded files")
    for name, digest in expected.items():
        file = path / name
        require(file.is_file() and not file.is_symlink() and 0 < file.stat().st_size <= MAX_ASSET, "invalid local asset")
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest, "download digest mismatch")
        if name.endswith(".whl"):
            with zipfile.ZipFile(file) as wheel:
                member = f"atlas_recall-{version}.dist-info/METADATA"
                require(wheel.namelist().count(member) == 1 and wheel.getinfo(member).file_size <= MAX_METADATA, "invalid wheel metadata")
                validate_metadata(wheel.read(member), version)
        else:
            with tarfile.open(file, "r:gz") as sdist:
                # Do not extract untrusted archive members or scan an unbounded tar.
                member = sdist.next()
                while member is not None:
                    require(member.size <= MAX_ASSET and sdist.offset <= 10 * MAX_ASSET, "oversized source archive")
                    if member.name == f"atlas_recall-{version}/PKG-INFO":
                        require(member.isfile() and member.size <= MAX_METADATA, "invalid source metadata")
                        validate_metadata(sdist.extractfile(member).read(), version)
                        break
                    member = sdist.next()
                require(member is not None, "missing source metadata")


def gh_json(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", endpoint], timeout=60))


def tag_commit(tag):
    obj = gh_json(f"repos/{REPO}/git/ref/tags/{tag}")["object"]
    for _ in range(5):
        if obj["type"] == "commit":
            return obj["sha"]
        require(obj["type"] == "tag", "tag does not point to a commit")
        obj = gh_json(f"repos/{REPO}/git/tags/{obj['sha']}")["object"]
    raise ValueError("too many nested tags")


def main():
    tag, commit = os.environ["RELEASE_TAG"], os.environ["RELEASE_COMMIT"]
    version, expected = parameters(tag, commit, os.environ["WHEEL_SHA256"], os.environ["SDIST_SHA256"])
    require(os.environ["GITHUB_REPOSITORY"].lower() == REPO.lower(), "wrong repository")
    require(os.environ["GITHUB_REF"] == "refs/heads/master", "publish only from master")
    require(tag_commit(tag) == commit, "tag commit mismatch")
    comparison = gh_json(f"repos/{REPO}/compare/{commit}...{os.environ['GITHUB_SHA']}")
    require(comparison["status"] in ("ahead", "identical") and comparison["merge_base_commit"]["sha"] == commit,
            "release commit is not an ancestor of the dispatched master revision")
    release = gh_json(f"repos/{REPO}/releases/tags/{tag}")
    validate_release(release, tag, expected)
    path = pathlib.Path("validated-dist")
    path.mkdir()
    for filename in expected:
        subprocess.run(["gh", "release", "download", tag, "--repo", REPO, "--pattern", filename, "--dir", str(path)], check=True, timeout=120)
    validate_files(path, expected, version)
    # Detect tag or asset edits during the download.
    require(tag_commit(tag) == commit, "tag moved during validation")
    validate_release(gh_json(f"repos/{REPO}/releases/tags/{tag}"), tag, expected)
    print("Validated both exact release distributions:", version)


if __name__ == "__main__":
    main()
