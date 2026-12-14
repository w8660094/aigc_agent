import pytest

from public_agent.harness.genome import HarnessArchive, HarnessGenome, default_baseline_genome


@pytest.mark.parametrize("previous", [False, True])
def test_rollback_keeps_shared_genome_active(tmp_path, previous):
    archive = HarnessArchive(tmp_path)
    base = archive.ensure_baseline()
    if previous:
        archive.bind_active_genome("image", base.genome_id)
    archive.save_genome(HarnessGenome(genome_id="shared"))
    archive.approve_genome("shared", "video")
    archive.approve_genome("shared", "image")

    assert archive.rollback_genome("image").genome_id == base.genome_id
    active = archive.get_active_genome("video")
    assert active.genome_id == "shared"
    assert active.status == "active"
    with pytest.raises(ValueError, match="active"):
        archive.reject_genome("shared")


@pytest.mark.parametrize("problem", ["missing", "rejected", "noncompliant"])
def test_invalid_rollback_target_leaves_history_untouched(tmp_path, problem):
    archive = HarnessArchive(tmp_path)
    archive.ensure_baseline()
    previous = HarnessGenome(genome_id="previous")
    path = archive.save_genome(previous)
    archive.approve_genome("previous")
    archive.save_genome(HarnessGenome(genome_id="current"))
    archive.approve_genome("current")
    if problem == "missing":
        path.unlink()
    elif problem == "rejected":
        archive.reject_genome("previous")
    else:
        invalid = archive.load_genome("previous")
        invalid.compliance_pass_rate = 0.5
        archive.save_genome(invalid)
    before = archive.get_bindings()
    with pytest.raises(ValueError):
        archive.rollback_genome()
    assert archive.get_bindings() == before
    assert archive.get_active_genome().status == "active"


def test_custom_only_rollback_establishes_real_default_not_an_unapproved_candidate(tmp_path):
    archive = HarnessArchive(tmp_path)
    archive.save_genome(HarnessGenome(genome_id="custom"))
    archive.approve_genome("custom", "image")
    archive.save_genome(HarnessGenome(genome_id="pending"))
    restored = archive.rollback_genome("image")
    assert restored.genome_id == default_baseline_genome().genome_id
    assert archive.get_active_genome("image") == restored
    assert archive.load_genome("pending").status == "proposed"


def test_direct_binding_checks_compliance_before_replacing_active(tmp_path):
    archive = HarnessArchive(tmp_path)
    base = archive.ensure_baseline()
    archive.save_genome(HarnessGenome(genome_id="invalid", compliance_pass_rate=0.5))
    with pytest.raises(ValueError, match="compliance_pass_rate"):
        archive.bind_active_genome("default", "invalid")
    assert archive.get_active_genome() == base


@pytest.mark.parametrize("problem", ["proposed", "modified"])
def test_same_id_does_not_authorize_an_untrusted_baseline(tmp_path, problem):
    archive = HarnessArchive(tmp_path)
    candidate = default_baseline_genome()
    if problem == "proposed":
        candidate.status = "proposed"
    else:
        candidate.routing_overrides.clear()
    archive.save_genome(candidate)
    with pytest.raises(ValueError, match="baseline"):
        archive.ensure_baseline()
    assert archive.get_bindings() == {}
    assert archive.load_genome(candidate.genome_id) == candidate


def test_trusted_archived_baseline_can_be_restored(tmp_path):
    archive = HarnessArchive(tmp_path)
    base = default_baseline_genome()
    base.status = "archived"
    archive.save_genome(base)
    assert archive.ensure_baseline().status == "active"
    assert archive.get_bindings() == {"default": [base.genome_id]}


@pytest.mark.parametrize("model_key", ["default", "image"])
def test_corrupt_current_genome_does_not_mutate_rollback_state(tmp_path, model_key):
    archive = HarnessArchive(tmp_path)
    if model_key == "default":
        archive.ensure_baseline()
    current = archive.save_genome(HarnessGenome(genome_id="current"))
    archive.approve_genome("current", model_key)
    current.write_text("{", encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError):
        archive.rollback_genome(model_key)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before
