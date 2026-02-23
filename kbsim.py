import keyboard

class KeyboardEventSimulatorKeyboard:
    def __init__(self):
        pass

    def press_key(self, vk_code):
        keyboard.press(vk_code)

    def release_key(self, vk_code):
        keyboard.release(vk_code)

KeyboardEventSimulator = KeyboardEventSimulatorKeyboard
#KeyboardEventSimulator = KeyboardEventSimulatorArduino
