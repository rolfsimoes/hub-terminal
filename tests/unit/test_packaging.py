import pathlib
import re
import tomllib

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/rolfsimoes/hub-terminal"
RELEASE_VERSION = "0.1.0"
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "release.yml"
CHECK = WORKFLOWS / "check.yml"


@pytest.fixture(scope="module")
def pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def project(pyproject):
    return pyproject["project"]


def test_license_is_declared_as_pep_639_mit(project):
    assert project["license"] == "MIT"
    assert "LICENSE" in project["license-files"]


def test_build_backend_supports_pep_639(pyproject):
    requirements = pyproject["build-system"]["requires"]
    minimums = []
    for requirement in requirements:
        match = re.match(r"\s*setuptools\s*>=\s*(\d+)", requirement)
        if match:
            minimums.append(int(match.group(1)))
    assert minimums, requirements
    assert max(minimums) >= 77


def test_depends_on_hub_client(project):
    assert project["dependencies"] == ["hub-client>=0.1.0,<0.2"]


def test_authors(project):
    authors = project["authors"]
    assert authors
    assert all(isinstance(author.get("name"), str) and author["name"] for author in authors)


def test_keywords(project):
    keywords = project["keywords"]
    assert isinstance(keywords, list)
    assert keywords
    assert all(isinstance(keyword, str) and keyword for keyword in keywords)


def test_classifiers_are_present_and_without_license(project):
    classifiers = project["classifiers"]
    assert classifiers
    assert "Programming Language :: Python :: 3" in classifiers
    assert "Programming Language :: Python :: 3.11" in classifiers
    assert not [entry for entry in classifiers if entry.startswith("License ::")]


def test_classifiers_are_valid_trove_classifiers(project):
    trove = pytest.importorskip("trove_classifiers")
    invalid = [entry for entry in project["classifiers"] if entry not in trove.classifiers]
    assert invalid == []


def test_license_file():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert lines[0] == "MIT License"
    assert re.search(r"^Copyright \(c\) \d{4} \S", text, re.MULTILINE)
    assert "Permission is hereby granted, free of charge" in text


def test_gitignore_excludes_build_artifacts():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    lines = [line.strip() for line in lines]
    for entry in ("/build/", "/dist/", "*.egg-info/"):
        assert entry in lines


def test_urls_point_to_the_public_mirror(project):
    urls = project["urls"]
    assert urls["Homepage"].rstrip("/") == REPOSITORY
    for key in ("Homepage", "Repository", "Issues"):
        assert key in urls
        assert urls[key].startswith(REPOSITORY)


def test_version_is_0_1_0(project):
    assert project["version"] == RELEASE_VERSION


def test_beta_development_status(project):
    assert "Development Status :: 4 - Beta" in project["classifiers"]


# --- release workflow ---


def _workflow():
    assert WORKFLOW.is_file(), f"missing {WORKFLOW}"
    return WORKFLOW.read_text(encoding="utf-8")


def _workflow_code():
    lines = _workflow().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_release_workflow_triggers_only_on_published_release():
    text = _workflow_code()
    match = re.search(r"^on:\s*\n((?:[ \t]+.*\n?|\n)+)", text, re.MULTILINE)
    assert match, "no on: block"
    block = match.group(1)
    triggers = re.findall(r"^  (\w+):", block, re.MULTILINE)
    assert triggers == ["release"]
    assert re.search(r"^  release:\s*\n    types:\s*\[\s*published\s*\]\s*$", block, re.M)
    assert "push" not in block
    assert "tags" not in block
    assert "pull_request" not in text
    assert "workflow_dispatch" not in text
    assert "schedule" not in text


def test_project_urls_have_no_changelog(project):
    assert "Changelog" not in project["urls"]


def test_no_changelog_file():
    assert not (ROOT / "CHANGELOG.md").exists()


def test_no_other_workflows():
    # The public copy holds only check and release; the private repo also
    # holds the four flow workflows. The names are built from parts, so
    # this file does not hold them.
    required = {"check" + ".yml", "release" + ".yml"}
    fork = {"mirror" + ".yml", "sync-fork" + ".yml", "upstream-pr" + ".yml", "prumo" + ".yml"}
    present = {path.name for path in WORKFLOWS.glob("*")}
    assert required <= present
    assert present <= required | fork


def test_release_workflow_has_build_and_publish_jobs():
    text = _workflow_code()
    assert re.search(r"^  build:", text, re.MULTILINE)
    assert re.search(r"^  publish:", text, re.MULTILINE)
    assert re.search(r"needs:\s*\[?\s*build\s*\]?", text)


def test_release_workflow_uses_trusted_publishing():
    text = _workflow_code()
    assert re.search(r"^\s+id-token:\s*write\s*$", text, re.MULTILINE)
    assert re.search(r"^\s+environment:\s*pypi\s*$", text, re.MULTILINE)
    assert re.search(r"uses:\s*pypa/gh-action-pypi-publish@\S+", text)


def test_release_workflow_has_no_secrets():
    text = _workflow_code()
    assert "secrets." not in text
    assert not re.search(r"^\s*password\s*:", text, re.MULTILINE)
    assert "PYPI_API_TOKEN" not in text


def test_release_workflow_builds_and_checks_the_distribution():
    text = _workflow_code()
    assert "python -m build" in text
    assert re.search(r"twine check\s+--strict", text)
    assert "actions/upload-artifact" in text
    assert "actions/download-artifact" in text


def test_release_workflow_compares_tag_with_project_version():
    text = _workflow_code()
    assert "GITHUB_REF_NAME" in text or "github.ref_name" in text
    assert "pyproject.toml" in text
    assert re.search(r"\$\{\w+#v\}", text) or "lstrip" in text or "removeprefix" in text


def test_release_jobs_run_only_for_the_public_owner():
    text = _workflow_code()
    guard = re.compile(
        r"^    if:\s*github\.repository_owner\s*==\s*['\"]rolfsimoes['\"]\s*$", re.MULTILINE
    )
    for job in ("build", "publish"):
        match = re.search(rf"^  {job}:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
        assert match, f"no {job} job"
        assert guard.search(match.group(1)), f"{job} job lacks the repository_owner guard"


def test_release_workflow_names_no_package_of_another_project():
    text = _workflow_code()
    assert "hub-client" not in text
    assert "hubclient" not in text


def test_release_checks_out_full_history():
    text = _workflow_code()
    assert re.search(r"fetch-depth:\s*0\b", text)


def test_release_requires_the_tagged_commit_on_the_default_branch_before_build():
    text = _workflow_code()
    match = re.search(
        r"git merge-base --is-ancestor[^\n]*origin/"
        r"(?:\$\{\{\s*github\.event\.repository\.default_branch\s*\}\}|main)",
        text,
    )
    assert match, "no ancestor check against origin/<default branch>"
    build = text.find("python -m build")
    assert build != -1
    assert match.start() < build, "the branch check must come before the build"


def test_release_workflow_calls_check_before_build():
    text = _workflow_code()
    match = re.search(r"^  check:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
    assert match, "no check job"
    assert re.search(r"^    uses:\s*\./\.github/workflows/check\.yml\s*$", match.group(1), re.M)
    build = re.search(r"^  build:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
    assert build, "no build job"
    assert re.search(r"^    needs:\s*(\[\s*check\s*\]|check)\s*$", build.group(1), re.M)


# --- check workflow ---


def _check_code():
    assert CHECK.is_file(), f"missing {CHECK}"
    lines = CHECK.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_check_workflow_is_reusable_with_an_optional_tree_input():
    text = _check_code()
    match = re.search(r"^on:\s*\n((?:[ \t]+.*\n?|\n)+)", text, re.MULTILINE)
    assert match, "no on: block"
    block = match.group(1)
    assert re.search(r"^  workflow_call:", block, re.MULTILINE)
    tree = re.search(r"^      tree:\n((?:        .*\n?)+)", block, re.MULTILINE)
    assert tree, "no input tree"
    assert re.search(r"^\s+type:\s*string\s*$", tree.group(1), re.MULTILINE)
    assert not re.search(r"^\s+required:\s*true\s*$", tree.group(1), re.MULTILINE)
    for trigger in ("push:", "pull_request", "workflow_dispatch", "schedule"):
        assert trigger not in block


def test_check_workflow_has_only_read_permissions():
    text = _check_code()
    match = re.search(r"^permissions:\s*\n((?:[ \t]+.*\n?)+)", text, re.MULTILINE)
    assert match, "no top-level permissions"
    entries = re.findall(r"^\s+([\w-]+):\s*(\S+)\s*$", match.group(1), re.MULTILINE)
    assert entries == [("contents", "read")]
    assert "write" not in text
    assert "secrets." not in text


def test_check_workflow_runs_both_suites_and_ruff():
    text = _check_code()
    assert re.search(r"pytest\b[^\n]*-m\s+unit\b", text)
    assert re.search(r"pytest\b[^\n]*-m\s+integration\b", text)
    # The unit suite includes tests/prumo/test_r10_lint.py, which runs ruff check and format.
    assert "ruff check" in text
    assert "ruff format --check" in text


def test_check_workflow_extracts_the_tree_artifact():
    text = _check_code()
    assert "inputs.tree" in text
    assert "actions/download-artifact" in text
    assert re.search(r"tar\s+-?x\w*f?\s[^\n]*tree\.tar|tree\.tar", text)
    assert re.search(r"\btar\b[^\n]*\bx", text)
    assert "actions/checkout" in text


@pytest.mark.parametrize("path", [CHECK, WORKFLOW], ids=lambda path: path.name)
def test_workflow_actions_are_pinned_by_sha(path):
    assert path.is_file(), f"missing {path}"
    lines = path.read_text(encoding="utf-8").splitlines()
    remote = []
    for line in lines:
        match = re.match(r"\s*-?\s*uses:\s*(\S+)", line)
        if match and not match.group(1).startswith("./"):
            remote.append(match.group(1))
    assert remote
    unpinned = [use for use in remote if not re.search(r"@[0-9a-f]{40}$", use)]
    assert unpinned == []


def test_check_workflow_declares_an_optional_string_tag_input():
    text = _check_code()
    match = re.search(r"^on:\s*\n((?:[ \t]+.*\n?|\n)+)", text, re.MULTILINE)
    assert match, "no on: block"
    tag = re.search(r"^      tag:\n((?:        .*\n?)+)", match.group(1), re.MULTILINE)
    assert tag, "no input tag"
    assert re.search(r"^\s+type:\s*string\s*$", tag.group(1), re.MULTILINE)
    assert not re.search(r"^\s+required:\s*true\s*$", tag.group(1), re.MULTILINE)


def test_check_workflow_passes_the_tag_to_the_unit_tests_through_env():
    text = _check_code()
    match = re.search(r"^      - name: Unit tests\n((?:        .*\n|\n)+)", text, re.MULTILINE)
    assert match, "no Unit tests step"
    step = match.group(1)
    assert re.search(r"^        env:\s*\n(?:          .*\n)*?          RELEASE_TAG: ", step, re.M)
    assert re.search(r"^\s+RELEASE_TAG:\s*\$\{\{\s*inputs\.tag\s*\}\}\s*$", step, re.M)
    run = re.search(r"^        run:.*$", step, re.MULTILINE)
    assert run and "${{" not in run.group(0)


def test_pytest_configuration(pyproject):
    options = pyproject["tool"]["pytest"]["ini_options"]
    assert options["asyncio_mode"] == "auto"
    assert options["asyncio_default_fixture_loop_scope"] == "function"


def test_pytest_asyncio_knows_the_fixture_loop_scope_option(project):
    # --strict-config rejects the option on pytest-asyncio before 0.24.
    assert "pytest-asyncio>=0.24" in project["optional-dependencies"]["test"]
