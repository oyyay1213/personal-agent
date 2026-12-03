"""Computer Use 虚拟桌面测试。"""
from pa.computer import ComputerUse, VirtualDesktop
from pa.tools import ToolRegistry


def test_screenshot_home():
    desktop = VirtualDesktop()
    shot = desktop.screenshot()
    assert shot["screen"] == "home"
    ids = [e["id"] for e in shot["elements"]]
    assert "icon_notes" in ids


def test_click_opens_notes():
    desktop = VirtualDesktop()
    msg = desktop.click("icon_notes")
    assert "便签" in msg
    assert desktop.screen == "notes" and desktop.focused == "notes_editor"


def test_type_and_save():
    desktop = VirtualDesktop()
    desktop.click("icon_notes")
    desktop.type_text("买牛奶")
    desktop.press_key("ctrl+s")
    assert desktop.fs["/notes/便签.txt"] == "买牛奶"


def test_type_without_focus_raises():
    desktop = VirtualDesktop()
    try:
        desktop.type_text("无焦点")
        assert False, "应抛出无焦点错误"
    except ValueError:
        pass


def test_unknown_element_and_action():
    desktop = VirtualDesktop()
    try:
        desktop.click("不存在")
        assert False
    except ValueError:
        pass
    reg = ToolRegistry()
    ComputerUse(desktop).register(reg)
    result = reg.call("computer", {"action": "fly"})
    assert not result.ok and "未知动作" in result.error


def test_computer_tool_full_flow():
    reg = ToolRegistry()
    cu = ComputerUse()
    cu.register(reg)
    assert reg.call("computer", {"action": "screenshot"}).ok
    assert reg.call("computer", {"action": "click", "target": "icon_notes"}).ok
    assert reg.call("computer", {"action": "type_text", "text": "测试"}).ok
    assert reg.call("computer", {"action": "press_key", "key": "ctrl+s"}).ok
    assert cu.desktop.fs["/notes/便签.txt"] == "测试"