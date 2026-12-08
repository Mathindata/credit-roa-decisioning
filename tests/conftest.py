import pytest

from creditroa.train import main as train_main


@pytest.fixture(scope="session")
def trained_dirs(tmp_path_factory):
    """Train once on small synthetic data; every test reuses the artifacts."""
    base = tmp_path_factory.mktemp("run")
    models, reports = base / "models", base / "reports"
    meta = train_main(["--synthetic", "30000", "--xgb-trees", "150",
                       "--models-dir", str(models), "--reports-dir", str(reports)])
    return models, reports, meta
