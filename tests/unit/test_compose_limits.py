"""docker-compose-remote.yml caps our containers' memory.

On a 7.2 GiB VM shared with another team, an uncapped leak in either container
would take the whole VM down; capped, Docker OOM-kills and restarts just that
container, and the watchdog reports the restart.
"""
from pathlib import Path

import yaml


def test_both_services_have_a_memory_cap():
    compose = yaml.safe_load(Path("docker-compose-remote.yml").read_text(encoding="utf-8"))
    for service in ("bot", "phoenix"):
        assert compose["services"][service].get("mem_limit") == "2g", service
