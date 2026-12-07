import pytest

from logpulse.config import config
from logpulse.parse.drain import DrainParser, extract_params, variable_positions
from logpulse.parse.masking import Masker, rust_available
from logpulse.parse.validate import grouping_accuracy, validate

UUID = "544fd51c-4edc-4780-baae-ba1d80a0acfc"


@pytest.mark.parametrize(
    "message, masked",
    [
        ("link R23-M1-N8-I:J18-U11 down", "link <*> down"),
        ("midplane R23-M1 restarting", "midplane <*> restarting"),
        (f"for instance {UUID}", "for instance <*>"),
        (f"[req-{UUID} done]", "[<*> done]"),
        ("from 10.11.10.1 ok", "from <*> ok"),
        ("to 172.16.96.116:33569 closed", "to <*> closed"),
        ("via 10.11.21.122,10.11.10.1 ok", "via <*> ok"),
        ("iar 0x00544eb8 dear 0X1F", "iar <*> dear <*>"),
        ("tenant 54fadb412c4e40cdbaed9335e4c35a9e", "tenant <*>"),
        ("error loading /g/g90/glosli/prog.exe now", "error loading <*> now"),
        (f"GET /v2/{UUID}/servers ok", "GET <*> ok"),
        ("used_ram=2560MB used_disk=20GB", "used_ram=<*>MB used_disk=<*>GB"),
        ("took 19.84 seconds, 3 times", "took <*> seconds, <*> times"),
        ("core.275 and E55 rank 0", "core.<*> and E55 rank <*>"),
        ("instruction cache parity error", "instruction cache parity error"),
    ],
)
def test_masks(message, masked):
    result = Masker()(message)
    assert result == masked
    # Parameter extraction relies on masks never adding or removing tokens.
    assert len(result.split()) == len(message.split())


def test_repeats_are_served_from_the_cache():
    parser = DrainParser("bgl")
    ids = [parser.add(f"generating core.{i}") for i in range(10)]
    assert len(set(ids)) == 1
    assert len(parser.cache) == 1
    assert parser.cache_hit_rate == 0.9
    assert parser.templates()[ids[0]] == "generating core.<*>"


def test_params_are_the_original_tokens():
    template = "took <*> seconds on <*>"
    positions = variable_positions(template)
    assert extract_params("took 19.84 seconds on 10.0.0.1", positions) == ["19.84", "10.0.0.1"]


def test_empty_message_gets_a_template():
    parser = DrainParser("bgl")
    template_id = parser.add("")
    assert parser.templates()[template_id] == "<empty>"


def test_state_is_saved(tmp_path):
    parser = DrainParser("bgl")
    parser.add("kernel panic")
    path = tmp_path / "drain.bin"
    parser.save(path)
    assert path.stat().st_size > 0


def test_grouping_accuracy():
    assert grouping_accuracy([1, 1, 2], ["a", "a", "b"]) == 1.0
    assert grouping_accuracy([1, 1, 1], ["a", "a", "b"]) == 0.0  # merged: nothing exact
    assert grouping_accuracy([1, 2, 3], ["a", "a", "b"]) == pytest.approx(1 / 3)  # split


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_grouping_accuracy_on_loghub_samples(dataset):
    if not list(config.samples_dir.glob("*_2k.log_structured.csv")):
        pytest.skip("Loghub samples not downloaded (scripts/download_data.sh)")
    assert validate(dataset)["grouping_accuracy"] >= 0.9


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_rust_and_python_backends_match_exactly(dataset):
    if not rust_available():
        pytest.skip("logpulse_parse_rs not installed")
    if not list(config.samples_dir.glob("*_2k.log_structured.csv")):
        pytest.skip("Loghub samples not downloaded (scripts/download_data.sh)")
    assert validate(dataset, backend="rust") == validate(dataset, backend="python")


def test_rust_and_python_masker_edge_cases():
    if not rust_available():
        pytest.skip("logpulse_parse_rs not installed")
    py_m = Masker(backend="python")
    rs_m = Masker(backend="rust")
    edge_cases = [
        "val 123.45abc end",
        "ip 1.2.3.4:80.5 end",
        "ip 1.2.3.4,5.6.7.8.9 end",
        "loc R00-M0-ABCD ok",
        "hex deadbeef 12345678 abcd1234",
        "GET /v2/544fd51c-4edc-4780-baae-ba1d80a0acfc/servers?limit=10&sort=asc",
        "size 512MiB 10GB 10GBx 4.5KiB",
        "nums -12 +3.14 --5 a-5 0.001",
    ]
    for msg in edge_cases:
        assert rs_m(msg) == py_m(msg), f"Mismatch on {msg!r}"
