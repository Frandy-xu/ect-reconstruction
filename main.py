# =============================
# 文件4: main.py（启动入口）
# =============================
import sys

from gui import GUI_MODE

if GUI_MODE == "qt":
    from PyQt5.QtWidgets import QApplication
    from gui import ECTApp

    def main():
        app = QApplication(sys.argv)
        window = ECTApp()
        window.show()
        sys.exit(app.exec_())

else:
    from model import reconstruct
    from database import generate_synthetic_data

    def main():
        print("运行无GUI测试模式...")
        img, perm, S, C = generate_synthetic_data(8)
        res = reconstruct(C, S, max_iter=3)
        assert res.x.shape[0] == 64
        print("[TEST PASS]")


if __name__ == "__main__":
    main()