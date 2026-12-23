# Publishing to PyPI

The package will be published as **`terminal-forge-rl`** (not on PyPI yet; until then install from GitHub,
see the README); the import name
stays `forge_rl` and the command stays `forge`. Publishing uses PyPI *Trusted Publishing*: GitHub Actions
proves its identity to PyPI, so no API token is stored anywhere.

## One-time setup

1. Create accounts on [pypi.org](https://pypi.org) and [test.pypi.org](https://test.pypi.org) (separate accounts).
2. On each site open *Your account → Publishing → Add a new pending publisher* and fill in:
   * PyPI project name: `terminal-forge-rl`
   * Owner: `mahmedahmed3355`
   * Repository name: `forge-rl`
   * Workflow name: `publish.yml`
   * Environment name: `pypi` on pypi.org, `testpypi` on test.pypi.org
3. In the GitHub repo open *Settings → Environments* and create two environments named `pypi` and
   `testpypi` (for `pypi` you can add yourself as a required reviewer, so nothing is published by accident).

## Dry run on TestPyPI

*Actions → publish → Run workflow → target: testpypi*. Then try it:

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ terminal-forge-rl
forge version
```

## Release

1. Set the same version in `pyproject.toml` (`version = "0.3.0"`) and `forge_rl/__init__.py`
   (`__version__ = "0.3.0"`), commit and push.
2. *Releases → Draft a new release*, tag `v0.3.0`, publish. The workflow checks that the tag matches the
   version, builds, tests the wheel and uploads to PyPI.

A version can be uploaded to PyPI only once. For a fix, bump the version (`0.2.1`) and release again.
