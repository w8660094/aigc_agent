import pytest

from aigc_agent.harness.genome import HarnessArchive, HarnessGenome, default_baseline_genome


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
