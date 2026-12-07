from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NRP_DIR = ROOT / "infra" / "nrp"


def test_every_nrp_job_excludes_all_known_faulty_nodes() -> None:
    faulty_nodes = set(yaml.safe_load((NRP_DIR / "faulty_nodes.yaml").read_text())["FAULTY_NODES"])
    manifests = sorted(NRP_DIR.glob("*-job.yaml"))

    assert manifests
    for manifest_path in manifests:
        manifest = yaml.safe_load(manifest_path.read_text())
        terms = (
            manifest["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]
            ["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        )
        excluded_nodes = {
            node
            for term in terms
            for expression in term.get("matchExpressions", [])
            if expression["key"] == "kubernetes.io/hostname"
            and expression["operator"] == "NotIn"
            for node in expression["values"]
        }
        assert excluded_nodes, f"{manifest_path.name} needs a hostname NotIn rule"
        assert faulty_nodes <= excluded_nodes, (
            f"{manifest_path.name} does not exclude {faulty_nodes - excluded_nodes}"
        )
