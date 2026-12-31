"""Hardware detection: parsing is tested against captured /proc text, so the
suite gives the same answer on any machine it runs on."""

import unittest

from llm_fit import hardware

MEMINFO_LAPTOP = """MemTotal:       16297432 kB
MemFree:         3211320 kB
MemAvailable:    9814224 kB
Buffers:          412880 kB
Cached:          5210240 kB
SwapTotal:       8388604 kB
SwapFree:        8388604 kB
"""

MEMINFO_PI = """MemTotal:        8123456 kB
MemFree:         4021184 kB
MemAvailable:    6710208 kB
Buffers:           82016 kB
Cached:          2011200 kB
"""

CPUINFO_X86 = """processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i5-1240P
physical id\t: 0
core id\t\t: 0
cpu cores\t: 6

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i5-1240P
physical id\t: 0
core id\t\t: 1
cpu cores\t: 6
"""

CPUINFO_ARM = """processor\t: 0
BogoMIPS\t: 108.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics
CPU implementer\t: 0x41
CPU part\t: 0xd0b

processor\t: 1
BogoMIPS\t: 108.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics
CPU implementer\t: 0x41
CPU part\t: 0xd0b
"""


class ParseMeminfoTest(unittest.TestCase):
    def test_reads_total_and_available(self):
        total, available = hardware.parse_meminfo(MEMINFO_LAPTOP)
        self.assertAlmostEqual(total, 15.54, places=1)
        self.assertAlmostEqual(available, 9.36, places=1)

    def test_falls_back_to_free_when_available_missing(self):
        total, available = hardware.parse_meminfo("MemTotal: 8388608 kB\nMemFree: 2097152 kB\n")
        self.assertAlmostEqual(total, 8.0, places=2)
        self.assertAlmostEqual(available, 2.0, places=2)

    def test_rejects_text_without_memtotal(self):
        with self.assertRaises(ValueError):
            hardware.parse_meminfo("Nothing useful here\n")


class ParseCpuinfoTest(unittest.TestCase):
    def test_x86_model_and_cores(self):
        model, cores = hardware.parse_cpuinfo(CPUINFO_X86)
        self.assertIn("i5-1240P", model)
        self.assertEqual(cores, 2)

    def test_arm_without_model_name(self):
        model, cores = hardware.parse_cpuinfo(CPUINFO_ARM)
        self.assertEqual(model, "")
        self.assertEqual(cores, 2)

    def test_single_core_minimum(self):
        _, cores = hardware.parse_cpuinfo("nonsense")
        self.assertEqual(cores, 1)


class DeviceTreeTest(unittest.TestCase):
    def test_strips_trailing_nul(self):
        raw = "Raspberry Pi 5 Model B Rev 1.0\x00"
        self.assertEqual(
            hardware.parse_device_tree_model(raw), "Raspberry Pi 5 Model B Rev 1.0"
        )

    def test_empty_becomes_none(self):
        self.assertIsNone(hardware.parse_device_tree_model("\x00\n"))


class MachineKindTest(unittest.TestCase):
    def test_pi_is_sbc(self):
        kind = hardware.detect_machine_kind(False, "Raspberry Pi 5 Model B Rev 1.0", "Cortex-A76")
        self.assertEqual(kind, "sbc")

    def test_battery_means_laptop(self):
        self.assertEqual(hardware.detect_machine_kind(True, None, "AMD Ryzen 7 7840U"), "laptop")

    def test_xeon_is_server(self):
        self.assertEqual(
            hardware.detect_machine_kind(False, None, "Intel(R) Xeon(R) 6975P-C"), "server"
        )

    def test_plain_desktop(self):
        self.assertEqual(hardware.detect_machine_kind(False, None, "AMD Ryzen 9 7900X"), "desktop")


class HardwareClassTest(unittest.TestCase):
    def _machine(self, total_ram_gb, kind="laptop", model=None):
        return hardware.Hardware(
            cpu_model="Test CPU",
            physical_cores=4,
            logical_cores=8,
            total_ram_gb=total_ram_gb,
            available_ram_gb=total_ram_gb / 2,
            machine_kind=kind,
            device_model=model,
            gpu=None,
            gpu_vram_gb=None,
            os_name="Linux",
            arch="x86_64",
        )

    def test_rounds_up_to_the_ram_bucket(self):
        self.assertEqual(self._machine(15.5).ram_bucket_gb, 16)
        self.assertEqual(self._machine(7.6).ram_bucket_gb, 8)
        self.assertEqual(self._machine(31.3).ram_bucket_gb, 32)

    def test_laptop_class(self):
        self.assertEqual(self._machine(15.5).hardware_class, "laptop-16gb")

    def test_pi_class_names_the_board(self):
        machine = self._machine(7.9, kind="sbc", model="Raspberry Pi 5 Model B Rev 1.0")
        self.assertEqual(machine.hardware_class, "raspberry-pi-5-8gb")

    def test_unknown_kind_gets_generic_name(self):
        self.assertEqual(
            hardware.hardware_class_for("toaster", 16), "machine-16gb"
        )

    def test_to_dict_includes_class(self):
        data = self._machine(15.5).to_dict()
        self.assertEqual(data["hardware_class"], "laptop-16gb")
        self.assertEqual(data["ram_bucket_gb"], 16)


class DetectTest(unittest.TestCase):
    def test_detect_returns_a_usable_machine(self):
        machine = hardware.detect()
        self.assertGreater(machine.logical_cores, 0)
        self.assertGreaterEqual(machine.total_ram_gb, 0)
        self.assertTrue(machine.hardware_class)
        self.assertIn(machine.machine_kind, ("laptop", "desktop", "sbc", "server"))


if __name__ == "__main__":
    unittest.main()
