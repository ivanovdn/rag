import pytest
from pydantic import ValidationError

import config
from config import Settings, inert_env_keys


def test_the_list_check_is_off_by_default():
    cfg = Settings(_env_file=None)
    assert (cfg.policy_list_mode, cfg.policy_list_confidence_floor, cfg.policies_page_url,
            cfg.policy_list_topic_min_score) == ("off", 0.8, "", 0.2)
    assert cfg.policy_list_runs is False


def test_a_mode_other_than_off_watch_or_on_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, policy_list_mode="maybe")


@pytest.mark.parametrize("mode", ["watch", "on"])
def test_the_list_check_runs_in_watch_and_on(mode):
    assert Settings(_env_file=None, policy_list_mode=mode).policy_list_runs is True


def test_the_router_kill_switch_turns_the_list_check_off_too():
    assert Settings(_env_file=None, policy_list_mode="on", router_enabled=False).policy_list_runs is False


@pytest.fixture
def topics_on(monkeypatch):
    """Topic lists ship off, which alone makes the topic floor inert: the other reasons need them on."""
    monkeypatch.setattr(config, "POLICY_LIST_TOPICS", True)


@pytest.mark.parametrize("key", ["POLICY_LIST_CONFIDENCE_FLOOR", "POLICIES_PAGE_URL", "POLICY_LIST_TOPIC_MIN_SCORE"])
def test_list_settings_are_named_while_the_check_is_off(key, topics_on):
    cfg = Settings(_env_file=None, reranker_enabled=True)
    reported = inert_env_keys(cfg, env_text=f"{key}=x\n", environ={})
    assert any(key in r for r in reported), reported


@pytest.mark.parametrize("key", ["POLICY_LIST_MODE", "POLICY_LIST_CONFIDENCE_FLOOR", "POLICIES_PAGE_URL",
                                 "POLICY_LIST_TOPIC_MIN_SCORE"])
def test_list_settings_are_named_while_the_router_is_off(key, topics_on):
    cfg = Settings(_env_file=None, router_enabled=False, policy_list_mode="on", reranker_enabled=True)
    reported = inert_env_keys(cfg, env_text=f"{key}=x\n", environ={})
    assert any(key in r for r in reported), reported


def test_the_topic_floor_is_named_while_the_reranker_is_off(topics_on):
    cfg = Settings(_env_file=None, policy_list_mode="on", reranker_enabled=False)
    reported = inert_env_keys(cfg, env_text="POLICY_LIST_TOPIC_MIN_SCORE=0.5\n", environ={})
    assert any("POLICY_LIST_TOPIC_MIN_SCORE" in r for r in reported), reported


def test_list_settings_are_left_alone_while_the_check_runs(topics_on):
    cfg = Settings(_env_file=None, policy_list_mode="watch", reranker_enabled=True)
    text = ("POLICY_LIST_MODE=watch\nPOLICY_LIST_CONFIDENCE_FLOOR=0.8\n"
            "POLICIES_PAGE_URL=https://example.test/p\nPOLICY_LIST_TOPIC_MIN_SCORE=0.5\n")
    assert inert_env_keys(cfg, env_text=text, environ={}) == []


def test_topic_lists_ship_off():
    assert config.POLICY_LIST_TOPICS is False and Settings(_env_file=None).policy_list_topics is False


def test_the_topic_floor_is_named_while_topic_lists_are_off():
    """They ship off: the floor does nothing even with the check running and the reranker on."""
    cfg = Settings(_env_file=None, policy_list_mode="on", reranker_enabled=True)
    reported = inert_env_keys(cfg, env_text="POLICY_LIST_TOPIC_MIN_SCORE=0.5\n", environ={})
    assert any("POLICY_LIST_TOPIC_MIN_SCORE" in r and "topic lists" in r for r in reported), reported


@pytest.mark.parametrize("source", ["file", "environ"])
def test_an_env_line_turning_topic_lists_on_is_named_as_doing_nothing(source):
    """POLICY_LIST_TOPICS is a code constant, not a setting, so .env cannot turn topic lists
    on -- and in the container only the inert check can say so (unknown_env_keys cannot)."""
    cfg = Settings(_env_file=None, policy_list_mode="on", reranker_enabled=True)
    text, environ = ("POLICY_LIST_TOPICS=true\n", {}) if source == "file" else ("", {"POLICY_LIST_TOPICS": "true"})
    reported = inert_env_keys(cfg, env_text=text, environ=environ)
    assert any(r.startswith("POLICY_LIST_TOPICS is set") for r in reported), reported


def test_unit_tests_run_with_the_list_check_off():
    """A developer .env with POLICY_LIST_MODE=on must not send unit tests to the LLM."""
    assert config.settings.policy_list_mode == "off"
