"""Tests for Cascabel Heltec WiFi LoRa 32 V3 hardware contracts (rules a-f)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cascabel.airtime import calculate_lora_airtime_ms
from cascabel.hardware import check_hardware
from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import verify_program

PIN_CONFIG = Path(__file__).resolve().parent / "programs" / "pin_config.h"


def test_rule_4a_detects_gpio38_collision_and_proposes_free_pin(tmp_path: Path):
    """Rule 4(a) catches STD_DIG_PIN=38 vs STD_SD_CS=38 collision and proposes a free pin."""
    colliding_cfg = tmp_path / "pin_config.h"
    colliding_cfg.write_text(
        "#define STD_I2C_SDA 41\n"
        "#define STD_I2C_SCL 42\n"
        "#define STD_UART_TX 47\n"
        "#define STD_UART_RX 48\n"
        "#define STD_DIG_PIN 38\n"
        "#define STD_SD_CS   38\n"
        "#define STD_SD_MOSI 39\n"
        "#define STD_SD_MISO 40\n"
        "#define STD_SD_SCK  33\n"
        "#define STD_ADC_PIN 4\n",
        encoding="utf-8",
    )
    src = f"""
    board heltec_wifi_lora_32_V3;
    pin_config "{colliding_cfg.as_posix()}";
    fn ok() -> u8 {{ return 1; }}
    """
    prog = parse_source(src)
    hw = check_hardware(prog)
    assert not hw.passed
    rule_4a = [i for i in hw.issues if i.rule == "4a"]
    assert rule_4a
    msg = rule_4a[0].format()
    assert "38" in msg
    assert "STD_DIG_PIN" in msg
    assert "STD_SD_CS" in msg
    assert hw.free_pins
    assert any(str(p) in msg for p in hw.free_pins)


def test_rule_4a_passes_with_the_pins_of_a_real_board():
    """The wiring of a real board has no pin used twice."""
    assert PIN_CONFIG.is_file()
    src = f"""
    board heltec_wifi_lora_32_V3;
    pin_config "{PIN_CONFIG.as_posix()}";
    use_gpio led = 2;
    fn ok() -> u8 {{ return 1; }}
    """
    hw = check_hardware(parse_source(src))
    assert hw.passed, [i.format() for i in hw.issues]


@pytest.mark.parametrize(
    "pin",
    [
        8, 9, 10, 11, 12, 13, 14,  # SX1262 LoRa radio
        17, 18, 21,                # SSD1306 OLED
        19, 20, 43, 44,            # USB / UART0
        35,                        # Onboard LED
        36,                        # Vext control
        0, 3, 45, 46,              # Strapping pins
    ],
)
def test_rule_4b_rejects_every_reserved_pin(pin: int):
    src = f"""
    board heltec_wifi_lora_32_V3;
    use_gpio bad = {pin};
    fn ok() -> u8 {{ return 1; }}
    """
    hw = check_hardware(parse_source(src))
    assert not hw.passed
    assert any(i.rule == "4b" and str(pin) in i.message for i in hw.issues)


def test_rule_4c_i2c_shared_address_requires_who_am_i():
    bad_src = """
    board heltec_wifi_lora_32_V3;
    use_i2c mpu6050 at 0x68 who_am_i 0x75 expect [0x68, 0x70..=0x73];
    use_i2c ds3231 at 0x68;
    fn ok() -> u8 { return 1; }
    """
    hw_bad = check_hardware(parse_source(bad_src))
    assert not hw_bad.passed
    assert any(i.rule == "4c" and "0x68" in i.message for i in hw_bad.issues)

    # Also test when neither device checks WHO_AM_I
    bad_both = """
    board heltec_wifi_lora_32_V3;
    use_i2c mpu6050 at 0x68;
    use_i2c ds3231 at 0x68;
    fn ok() -> u8 { return 1; }
    """
    hw_bad2 = check_hardware(parse_source(bad_both))
    assert not hw_bad2.passed
    assert any(i.rule == "4c" for i in hw_bad2.issues)

    good_src = """
    board heltec_wifi_lora_32_V3;
    use_i2c mpu6050 at 0x68 who_am_i 0x75 expect [0x68, 0x70..=0x73];
    use_i2c rtc_probe at 0x68 who_am_i 0x0f expect [0x00];
    fn ok() -> u8 { return 1; }
    """
    hw_ok = check_hardware(parse_source(good_src))
    assert hw_ok.passed, [i.format() for i in hw_ok.issues]


def test_rule_4d_rejects_lora_payload_over_255():
    bad_cfg = """
    board heltec_wifi_lora_32_V3;
    lora_config sf 9 bw 125 cr 7 max_payload 256 airtime_budget_ms 5000;
    fn ok() -> u8 { return 1; }
    """
    hw_bad = check_hardware(parse_source(bad_cfg))
    assert not hw_bad.passed
    assert any(i.rule == "4d" and "255" in i.message for i in hw_bad.issues)

    # Also test Z3 contract catch when dynamic packet len can exceed max_payload
    bad_dyn = """
    board heltec_wifi_lora_32_V3;
    lora_config sf 9 bw 125 cr 7 max_payload 64 airtime_budget_ms 1000;
    fn send_big(n: u8(10..=100)) -> i32 {
        return lora_tx_len(n);
    }
    """
    prog = parse_source(bad_dyn)
    checked = TypeChecker(prog).check()
    rep = verify_program(checked)
    assert not rep.passed
    assert any(f.kind == "contract" for f in rep.all_failures())


def test_rule_4e_rejects_lora_airtime_over_budget():
    # SF9, BW125, CR 4/7: 100B payload takes ~742 ms (> 400 ms budget); 32B takes ~312 ms (<= 400 ms)
    toa_100 = calculate_lora_airtime_ms(payload_bytes=100, sf=9, bw_khz=125.0, cr=7)
    toa_32 = calculate_lora_airtime_ms(payload_bytes=32, sf=9, bw_khz=125.0, cr=7)
    assert toa_100 > 400.0
    assert toa_32 <= 400.0

    bad_src = """
    board heltec_wifi_lora_32_V3;
    lora_config sf 9 bw 125 cr 7 max_payload 100 airtime_budget_ms 400;
    fn ok() -> u8 { return 1; }
    """
    hw_bad = check_hardware(parse_source(bad_src))
    assert not hw_bad.passed
    assert any(i.rule == "4e" for i in hw_bad.issues)

    good_src = """
    board heltec_wifi_lora_32_V3;
    lora_config sf 9 bw 125 cr 7 max_payload 32 airtime_budget_ms 400;
    fn ok() -> u8 { return 1; }
    """
    hw_ok = check_hardware(parse_source(good_src))
    assert hw_ok.passed, [i.format() for i in hw_ok.issues]


def test_rule_4f_spi_bus_collision_heltec_vs_esp32s3():
    # On heltec_wifi_lora_32_V3, SX1262 uses FSPI -> SD on FSPI must FAIL, HSPI must PASS
    bad_heltec = """
    board heltec_wifi_lora_32_V3;
    use_spi sd bus FSPI cs 34 sck 33 miso 40 mosi 39;
    fn ok() -> u8 { return 1; }
    """
    hw_bh = check_hardware(parse_source(bad_heltec))
    assert not hw_bh.passed
    assert any(i.rule == "4f" and "FSPI" in i.message for i in hw_bh.issues)

    ok_heltec = """
    board heltec_wifi_lora_32_V3;
    use_spi sd bus HSPI cs 34 sck 33 miso 40 mosi 39;
    fn ok() -> u8 { return 1; }
    """
    assert check_hardware(parse_source(ok_heltec)).passed

    # On generic esp32s3, heltec_unofficial.h puts SX1262 on HSPI -> SD on HSPI must FAIL, FSPI must PASS
    bad_s3 = """
    board esp32s3;
    use_spi sd bus HSPI cs 34 sck 33 miso 40 mosi 39;
    fn ok() -> u8 { return 1; }
    """
    hw_bs3 = check_hardware(parse_source(bad_s3))
    assert not hw_bs3.passed
    assert any(i.rule == "4f" and "HSPI" in i.message for i in hw_bs3.issues)

    ok_s3 = """
    board esp32s3;
    use_spi sd bus FSPI cs 34 sck 33 miso 40 mosi 39;
    fn ok() -> u8 { return 1; }
    """
    assert check_hardware(parse_source(ok_s3)).passed
