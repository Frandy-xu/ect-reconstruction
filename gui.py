# =============================
# 文件3: gui.py（界面层）
# =============================

import numpy as np
import matplotlib

from model import reconstruct, objective_function
from database import generate_synthetic_data

try:
    from PyQt5.QtWidgets import (
        QMainWindow, QWidget, QVBoxLayout,
        QHBoxLayout, QPushButton, QLabel, QSlider, QDockWidget
    )
    from PyQt5.QtCore import Qt
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    matplotlib.use("Qt5Agg")
    GUI_MODE = "qt"
except Exception as e:
    print("[WARN] Qt 不可用:", e)
    matplotlib.use("Agg")
    GUI_MODE = "none"

import matplotlib.pyplot as plt


if GUI_MODE == "qt":

    class ECTApp(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("ECT 科研系统（分层架构）")
            self.resize(1200, 800)

            self.n = 16
            self.alpha = 1e-3
            self.max_iter = 30

            self.true_image, self.perm, self.S, self.C = generate_synthetic_data(self.n)

            # ===== 中央 =====
            self.fig_recon, self.ax_recon = plt.subplots()
            self.img_recon = self.ax_recon.imshow(np.zeros((self.n, self.n)))
            self.canvas_recon = FigureCanvas(self.fig_recon)
            self.setCentralWidget(self.canvas_recon)

            # ===== 左 =====
            dock_true = QDockWidget("True", self)
            self.addDockWidget(Qt.LeftDockWidgetArea, dock_true)
            fig_true, ax_true = plt.subplots()
            ax_true.imshow(self.true_image)
            dock_true.setWidget(FigureCanvas(fig_true))

            # ===== 右 =====
            dock_loss = QDockWidget("Loss", self)
            self.addDockWidget(Qt.RightDockWidgetArea, dock_loss)
            self.fig_loss, self.ax_loss = plt.subplots()
            self.loss = []
            self.canvas_loss = FigureCanvas(self.fig_loss)
            dock_loss.setWidget(self.canvas_loss)

            # ===== 底部 =====
            dock_control = QDockWidget("Control", self)
            self.addDockWidget(Qt.BottomDockWidgetArea, dock_control)

            ctrl = QWidget()
            layout = QHBoxLayout()
            ctrl.setLayout(layout)

            self.alpha_label = QLabel("alpha: 0.001")
            self.alpha_slider = QSlider(Qt.Horizontal)
            self.alpha_slider.setMinimum(1)
            self.alpha_slider.setMaximum(1000)
            self.alpha_slider.setValue(10)
            self.alpha_slider.valueChanged.connect(self.update_alpha)

            self.iter_label = QLabel("iter: 30")
            self.iter_slider = QSlider(Qt.Horizontal)
            self.iter_slider.setMinimum(10)
            self.iter_slider.setMaximum(100)
            self.iter_slider.setValue(30)
            self.iter_slider.valueChanged.connect(self.update_iter)

            self.btn = QPushButton("开始")
            self.btn.clicked.connect(self.run)

            layout.addWidget(self.alpha_label)
            layout.addWidget(self.alpha_slider)
            layout.addWidget(self.iter_label)
            layout.addWidget(self.iter_slider)
            layout.addWidget(self.btn)

            dock_control.setWidget(ctrl)

        def update_alpha(self):
            self.alpha = self.alpha_slider.value() / 10000
            self.alpha_label.setText(f"alpha: {self.alpha:.5f}")

        def update_iter(self):
            self.max_iter = self.iter_slider.value()
            self.iter_label.setText(f"iter: {self.max_iter}")

        def run(self):
            self.loss = []
            self.iter_count = 0

            def callback(xk):
                self.iter_count += 1

                img = xk.reshape(self.n, self.n)
                self.img_recon.set_data(img)
                self.canvas_recon.draw()

                l = objective_function(xk, self.C, self.S, self.alpha)
                self.loss.append(l)

                self.ax_loss.clear()
                self.ax_loss.plot(self.loss)
                self.canvas_loss.draw()

                from PyQt5.QtWidgets import QApplication
                QApplication.processEvents()

            reconstruct(self.C, self.S, self.alpha, self.max_iter, callback)