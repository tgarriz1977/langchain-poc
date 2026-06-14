from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "inputs"


def test_fixtures_presentes():
    nombres = sorted(p.name for p in FIXTURES.glob("art-*.md"))
    assert nombres == [
        "art-0104.md", "art-0157.md", "art-0177.md", "art-0179.md",
        "art-0184-bis.md", "art-0184-quinques.md", "art-0206.md",
        "art-0227-octies.md", "art-0227-quinquies.md",
    ]
