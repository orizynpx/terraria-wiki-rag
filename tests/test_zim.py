from terraria_rag.zim import read_entry_html, scan_archive, title_for_entry


class FakeItem:
    def __init__(self, content):
        self.content = memoryview(content)


class FakeEntry:
    def __init__(self, path, title, *, is_redirect=False, target=None, html=b""):
        self.path = path
        self.title = title
        self.is_redirect = is_redirect
        self._target = target
        self._item = FakeItem(html)

    def get_redirect_entry(self):
        if self._target is None:
            raise RuntimeError("not a redirect")
        return self._target

    def get_item(self):
        return self._item


class FakeArchive:
    def __init__(self, entries):
        self._entries = entries

    def iter_by_path(self):
        return iter(self._entries)


def test_scan_archive_separates_in_scope_pages_and_redirects():
    volcano = FakeEntry("A/Volcano", "Volcano")
    wall = FakeEntry("A/Wall_of_Flesh", "Wall of Flesh")
    entries = [
        FakeEntry("A/Zenith", "Zenith"),
        wall,
        volcano,
        FakeEntry("A/Fiery_Greatsword", "Fiery Greatsword", is_redirect=True, target=volcano),
        FakeEntry(
            "A/Tizona",
            "Tizona",
            is_redirect=True,
            target=FakeEntry("A/Legacy:Tizona", "Legacy:Tizona"),
        ),
        FakeEntry("A/Legacy:Tizona", "Legacy:Tizona"),
        FakeEntry("A/File:Zenith.png", "File:Zenith.png"),
        FakeEntry("Guide:Class_setups", "Guide:Class setups"),
    ]
    scan = scan_archive(FakeArchive(entries))
    assert set(scan.pages) == {"Zenith", "Wall of Flesh", "Volcano", "Guide:Class setups"}
    assert ("Fiery Greatsword", "Volcano") in scan.redirects
    assert ("Tizona", "Legacy:Tizona") in scan.redirects
    assert scan.total_entries == 8
    assert scan.redirect_entries == 2
    assert scan.pages["Zenith"] is entries[0]


def test_title_falls_back_to_article_path():
    assert title_for_entry(FakeEntry("A/S.D.M.G.", "S.D.M.G.")) == "S.D.M.G."
    assert title_for_entry(FakeEntry("A/True_Night%27s_Edge", "")) == "True Night's Edge"


def test_read_entry_html_decodes_utf8():
    entry = FakeEntry("A/Zenith", "Zenith", html="<p>Zénith</p>".encode())
    assert read_entry_html(entry) == "<p>Zénith</p>"
