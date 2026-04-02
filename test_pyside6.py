from PySide6.QtWidgets import QApplication, QMainWindow, QLabel
from PySide6.QtCore import Qt
import sys

class FenetreTest(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Test PySide6 ✅")
        self.setFixedSize(400, 200)

        label = QLabel("PySide6 fonctionne correctement ✅", self)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("font-size: 16px; color: green; font-weight: bold;")
        self.setCentralWidget(label)

app = QApplication(sys.argv)
fenetre = FenetreTest()
fenetre.show()
sys.exit(app.exec())