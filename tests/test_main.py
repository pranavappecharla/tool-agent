import os

import main


def test_dotenv_strips_quotes(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('A_KEY="abc"\nB_KEY=\'def\'\nC_KEY= ghi \n# D_KEY=no\n')
    for k in ("A_KEY", "B_KEY", "C_KEY", "D_KEY"):
        monkeypatch.delenv(k, raising=False)
    main.load_dotenv(str(env))
    assert (os.environ["A_KEY"], os.environ["B_KEY"], os.environ["C_KEY"]) == ("abc", "def", "ghi")
    assert "D_KEY" not in os.environ
