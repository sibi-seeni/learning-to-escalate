# App Lab needs a Python side for the app to run; the demo talks to the sketch from ~/l2e-board/demo.py instead.
import time

from arduino.app_utils import App


def loop():
    time.sleep(1)


App.run(user_loop=loop)
