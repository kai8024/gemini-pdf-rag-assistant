from dotenv import dotenv_values

from run_desktop import desktop_settings


def test_desktop_first_run_saves_key_in_the_data_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr("run_desktop.getpass", lambda _: "example-key-for-test")

    settings = desktop_settings()
    assert settings.data_dir == tmp_path
    assert settings.google_api_key == "example-key-for-test"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert dotenv_values(tmp_path / ".env")["GOOGLE_API_KEY"] == settings.google_api_key
