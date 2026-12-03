"""Computer Use：虚拟桌面沙箱 + 统一 computer 工具。

为让 Computer Use 能力可离线测试、可复现且不触碰真实系统，
实现了一个确定性虚拟桌面（元素树 + 虚拟文件系统）：
- screenshot：返回当前屏幕元素清单（id/类型/文本/坐标）；
- click：点击元素（打开应用/聚焦输入框）；
- type_text：向聚焦输入框输入文本；
- press_key：按键（如 ctrl+s 保存便签到虚拟文件系统）；
- scroll：滚动屏幕。

接入真实桌面时，可替换 VirtualDesktop 为 pyautogui 等适配器，
工具接口保持不变（适配器不在默认依赖中）。
"""

from dataclasses import dataclass


@dataclass
class UIElement:
    id: str
    kind: str          # button / textbox / label / icon
    text: str
    x: int
    y: int
    w: int = 120
    h: int = 40


class VirtualDesktop:
    """确定性虚拟桌面：home 屏 + 便签应用 + 虚拟文件系统。"""

    def __init__(self):
        self.screen = "home"
        self.focused: str | None = None
        self.fs: dict[str, str] = {}
        self._notes_buffer = ""
        self._saved_notes = ""
        self._home = [
            UIElement("icon_notes", "icon", "便签", 40, 60),
            UIElement("icon_calc", "icon", "计算器", 200, 60),
            UIElement("label_clock", "label", "09:00", 320, 20),
        ]
        self._notes = [
            UIElement("notes_editor", "textbox", "", 40, 80, 360, 240),
            UIElement("btn_save", "button", "保存", 40, 340),
            UIElement("btn_back", "button", "返回", 180, 340),
        ]

    # ---------- 动作 ----------
    def screenshot(self) -> dict:
        elements = self._home if self.screen == "home" else self._notes
        return {
            "screen": self.screen,
            "focused": self.focused,
            "elements": [
                {"id": e.id, "kind": e.kind, "text": e.text, "x": e.x, "y": e.y}
                for e in elements
            ],
        }

    def _find(self, target: str) -> UIElement | None:
        elements = self._home if self.screen == "home" else self._notes
        return next((e for e in elements if e.id == target), None)

    def click(self, target: str) -> str:
        el = self._find(target)
        if el is None:
            raise ValueError(f"屏幕上不存在元素: {target}")
        if el.id == "icon_notes":
            self.screen = "notes"
            self.focused = "notes_editor"
            return "已打开便签应用，输入框已聚焦"
        if el.id == "icon_calc":
            return "计算器应用未安装（演示桌面仅含便签）"
        if el.id == "notes_editor":
            self.focused = "notes_editor"
            return "输入框已聚焦"
        if el.id == "btn_save":
            return self.press_key("ctrl+s")
        if el.id == "btn_back":
            self.screen = "home"
            self.focused = None
            return "已返回主屏"
        return f"已点击 {el.text}"

    def type_text(self, text: str) -> str:
        if self.focused != "notes_editor":
            raise ValueError("当前没有聚焦的输入框")
        self._notes_buffer += text
        return f"已输入 {len(text)} 个字符"

    def press_key(self, key: str) -> str:
        if key.lower() == "ctrl+s":
            if self.screen != "notes":
                raise ValueError("便签未打开，无法保存")
            self.fs["/notes/便签.txt"] = self._notes_buffer
            self._saved_notes = self._notes_buffer
            return "已保存到 /notes/便签.txt"
        if key.lower() == "backspace" and self._notes_buffer:
            self._notes_buffer = self._notes_buffer[:-1]
            return "已删除 1 个字符"
        return f"按键 {key} 无绑定动作"

    def scroll(self, direction: str = "down") -> str:
        if direction not in ("up", "down"):
            raise ValueError("direction 只能是 up/down")
        return f"已向{'下' if direction == 'down' else '上'}滚动（演示桌面内容一屏内）"


class ComputerUse:
    """把虚拟桌面封装为统一的 computer 工具并注册。"""

    def __init__(self, desktop: VirtualDesktop | None = None):
        self.desktop = desktop or VirtualDesktop()

    def register(self, registry) -> None:
        desktop = self.desktop

        @registry.register
        def computer(action: str, target: str = "", text: str = "", key: str = "") -> dict | str:
            """操作虚拟桌面：action 取 screenshot/click/type_text/press_key/scroll。"""
            if action == "screenshot":
                return desktop.screenshot()
            if action == "click":
                return desktop.click(target)
            if action == "type_text":
                return desktop.type_text(text)
            if action == "press_key":
                return desktop.press_key(key)
            if action == "scroll":
                return desktop.scroll(target or "down")
            raise ValueError(f"未知动作: {action}")