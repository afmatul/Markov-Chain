# main.py
import sys
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QTableWidget, QTableWidgetItem, QPushButton, QLineEdit,
    QMessageBox, QHeaderView, QFrame, QDialog, QScrollArea, QTextEdit, QGridLayout
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from markov_model import validate_matrix, compute_transition, compute_final_distribution, normalize_rows_if_needed
from automata_graph import draw_automaton


class HelpDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Guía del Programa - Autómata Probabilístico (Markov)")
        self.resize(720, 560)
        self.setStyleSheet(open("style.qss").read())   # ← importante

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        header = QLabel("Guía del Programa")
        header.setObjectName("dialogTitle")
        header.setAlignment(Qt.AlignCenter)
        header.setFont(QFont("Segoe UI", 15, QFont.Bold))
        layout.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background-color: #ffffff; border: none;")

        content = QWidget()
        text_layout = QVBoxLayout(content)
        text_layout.setContentsMargins(10, 10, 10, 10)

        guide = QTextEdit()
        guide.setReadOnly(True)
        guide.setObjectName("helpText")
        guide.setHtml("""
        <h2>¿Qué es una Cadena de Markov?</h2>
        <p>Una <b>Cadena de Markov</b> es un modelo matemático que describe cómo
        un sistema cambia de estado de forma probabilística. Cada transición
        depende solo del <b>estado actual</b>, no de los anteriores.</p>

        <h3>¿Cómo usar el programa?</h3>
        <ol>
        <li>Define los 3 estados con texto (por ejemplo, Activo, Sobrecargado, Caído).</li>
        <li>Haz clic en <b>Aplicar estados</b> para actualizar los encabezados.</li>
        <li>Edita la matriz de transición <b>P</b> y el vector inicial <b>π₀</b>.</li>
        <li>Introduce los pasos <b>n</b> y presiona <b>Calcular</b>.</li>
        <li>Presiona <b>Visualizar Autómata</b> para ver el grafo de transiciones.</li>
        </ol>

        <h3>¿Qué representan los resultados?</h3>
        <p><b>Pⁿ</b> muestra las probabilidades acumuladas después de n pasos, y
        <b>πₙ</b> la probabilidad de encontrarse en cada estado.</p>

        <h3>Aplicaciones</h3>
        <p>Las cadenas de Markov se usan en seguridad informática, ingeniería,
        predicción de fallos, economía, salud, y más.</p>
        """)
        text_layout.addWidget(guide)
        scroll.setWidget(content)
        layout.addWidget(scroll)


class ResultsDialog(QDialog):
    """Ventana estilizada para mostrar resultados de Pⁿ y πₙ."""
    def __init__(self, states, Pn, pi_n):
        super().__init__()
        self.setWindowTitle("Resultados - Potencia de P y Distribución Final")
        self.resize(760, 520)
        self.setStyleSheet(open("style.qss").read())   # ← importante

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        header = QLabel("Resultados del Modelo")
        header.setObjectName("dialogTitle")
        header.setAlignment(Qt.AlignCenter)
        header.setFont(QFont("Segoe UI", 15, QFont.Bold))
        layout.addWidget(header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(10)
        layout.addLayout(grid)

        lbl_pn = QLabel("Matriz Pⁿ")
        lbl_pn.setFont(QFont("Segoe UI", 12, QFont.DemiBold))
        grid.addWidget(lbl_pn, 0, 0)

        self.table_pn = QTableWidget(3, 3)
        self.table_pn.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pn.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pn.setHorizontalHeaderLabels(states)
        self.table_pn.setVerticalHeaderLabels(states)
        for i in range(3):
            for j in range(3):
                item = QTableWidgetItem(f"{Pn[i, j]:.6f}")
                item.setTextAlignment(Qt.AlignCenter)
                self.table_pn.setItem(i, j, item)
        grid.addWidget(self.table_pn, 1, 0)

        lbl_pin = QLabel("Vector πₙ")
        lbl_pin.setFont(QFont("Segoe UI", 12, QFont.DemiBold))
        grid.addWidget(lbl_pin, 0, 1)

        self.table_pin = QTableWidget(3, 1)
        self.table_pin.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pin.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pin.setHorizontalHeaderLabels(["πₙ"])
        self.table_pin.setVerticalHeaderLabels(states)
        for i in range(3):
            item = QTableWidgetItem(f"{pi_n[0, i]:.6f}")
            item.setTextAlignment(Qt.AlignCenter)
            self.table_pin.setItem(i, 0, item)
        grid.addWidget(self.table_pin, 1, 1)

        percent_frame = QFrame()
        percent_layout = QVBoxLayout(percent_frame)
        percent_title = QLabel("Porcentajes por estado")
        percent_title.setFont(QFont("Segoe UI", 12, QFont.DemiBold))
        percent_layout.addWidget(percent_title)

        lines = []
        for j, name in enumerate(states):
            pct = 100.0 * pi_n[0, j]
            lines.append(f"• {name}: <b>{pct:.2f}%</b>")
        percent_lbl = QLabel("<br>".join(lines))
        percent_lbl.setWordWrap(True)
        percent_layout.addWidget(percent_lbl)
        layout.addWidget(percent_frame)

class MarkovWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Autómata Probabilístico - Cadenas de Markov")
        self.resize(1080, 700)
        self.setStyleSheet(open("style.qss").read())

        self.states = ["Activo", "Sobrecargado", "Caído"]  # por defecto
        self._build_ui()

    def _build_ui(self):
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(14)

        # Encabezado
        title = QLabel("AUTÓMATA PROBABILÍSTICO APLICANDO CADENAS DE MARKOV")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setObjectName("title")
        main_layout.addWidget(title)

        # Sección de estados
        states_frame = QFrame()
        states_layout = QHBoxLayout(states_frame)
        states_layout.setSpacing(10)

        states_layout.addWidget(QLabel("Estado 1:"))
        self.state1 = QLineEdit(self.states[0])
        self.state1.setPlaceholderText("Ej.: Activo")
        states_layout.addWidget(self.state1)

        states_layout.addWidget(QLabel("Estado 2:"))
        self.state2 = QLineEdit(self.states[1])
        self.state2.setPlaceholderText("Ej.: Sobrecargado")
        states_layout.addWidget(self.state2)

        states_layout.addWidget(QLabel("Estado 3:"))
        self.state3 = QLineEdit(self.states[2])
        self.state3.setPlaceholderText("Ej.: Caído")
        states_layout.addWidget(self.state3)

        self.apply_states_btn = QPushButton("Aplicar estados")
        self.apply_states_btn.setObjectName("applyBtn")
        self.apply_states_btn.clicked.connect(self.apply_states)
        states_layout.addWidget(self.apply_states_btn)

        self.help_btn = QPushButton("Guía")
        self.help_btn.setObjectName("helpBtn")
        self.help_btn.clicked.connect(self.show_help)
        states_layout.addWidget(self.help_btn)

        main_layout.addWidget(states_frame)

        # Cuerpo: Matriz P (3x3) y Vector π0 (1x3) lado a lado
        body_frame = QFrame()
        body_layout = QHBoxLayout(body_frame)
        body_layout.setSpacing(18)

        # Matriz P
        left_frame = QFrame()
        left_layout = QVBoxLayout(left_frame)
        lbl_p = QLabel("Matriz de transición (P)")
        lbl_p.setFont(QFont("Segoe UI", 12, QFont.DemiBold))
        left_layout.addWidget(lbl_p)

        self.table_P = QTableWidget(3, 3)
        self.table_P.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_P.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_P.setHorizontalHeaderLabels(self.states)
        self.table_P.setVerticalHeaderLabels(self.states)
        self._fill_default_P()
        left_layout.addWidget(self.table_P)

        body_layout.addWidget(left_frame, 2)

        # Vector π0
        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)
        lbl_pi = QLabel("Vector inicial (π₀)")
        lbl_pi.setFont(QFont("Segoe UI", 12, QFont.DemiBold))
        right_layout.addWidget(lbl_pi)

        self.table_pi0 = QTableWidget(3, 1)
        self.table_pi0.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pi0.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_pi0.setHorizontalHeaderLabels(["π₀"])
        self.table_pi0.setVerticalHeaderLabels(self.states)
        self._fill_default_pi0()
        right_layout.addWidget(self.table_pi0)

        body_layout.addWidget(right_frame, 1)
        main_layout.addWidget(body_frame)

        # Parámetros
        params_frame = QFrame()
        params_layout = QHBoxLayout(params_frame)
        params_layout.addWidget(QLabel("Pasos (n):"))
        self.n_input = QLineEdit("3")
        self.n_input.setFixedWidth(90)
        params_layout.addWidget(self.n_input)
        params_layout.addStretch()
        main_layout.addWidget(params_frame)

        # Botones de acción
        buttons_layout = QHBoxLayout()
        self.calc_btn = QPushButton("Calcular")
        self.calc_btn.setObjectName("calcBtn")
        self.calc_btn.clicked.connect(self.calculate)

        self.graph_btn = QPushButton("Visualizar Autómata")
        self.graph_btn.setObjectName("graphBtn")
        self.graph_btn.clicked.connect(self.visualize)

        self.clear_btn = QPushButton("Limpiar")
        self.clear_btn.setObjectName("clearBtn")
        self.clear_btn.clicked.connect(self.clear_all)

        buttons_layout.addWidget(self.calc_btn)
        buttons_layout.addWidget(self.graph_btn)
        buttons_layout.addWidget(self.clear_btn)
        main_layout.addLayout(buttons_layout)

        # Pie: Mensajes/validación
        self.footer_msg = QLabel("")
        self.footer_msg.setObjectName("footer")
        main_layout.addWidget(self.footer_msg)

        self.setCentralWidget(main_widget)

    # Helpers UI
    def _fill_default_P(self):
        P = [[0.7, 0.2, 0.1],
             [0.3, 0.4, 0.3],
             [0.2, 0.3, 0.5]]
        for i in range(3):
            for j in range(3):
                it = QTableWidgetItem(str(P[i][j]))
                it.setTextAlignment(Qt.AlignCenter)
                self.table_P.setItem(i, j, it)

    def _fill_default_pi0(self):
        v = [1.0, 0.0, 0.0]
        for j in range(3):
            it = QTableWidgetItem(str(v[j]))
            it.setTextAlignment(Qt.AlignCenter)
            self.table_pi0.setItem(0, j, it)

    def apply_states(self):
        s1 = self.state1.text().strip()
        s2 = self.state2.text().strip()
        s3 = self.state3.text().strip()

        if not s1 or not s2 or not s3:
            QMessageBox.warning(self, "Estados inválidos", "Debes definir los 3 estados (texto no vacío).")
            return

        self.states = [s1, s2, s3]

        self.table_P.setHorizontalHeaderLabels(self.states)
        self.table_P.setVerticalHeaderLabels(self.states)

        # Header horizontal
        h_header_P = self.table_P.horizontalHeader()
        h_header_P.setFixedHeight(50)
        for i in range(3):
            self.table_P.setColumnWidth(i, 160)

        # Header vertical
        v_header_P = self.table_P.verticalHeader()
        v_header_P.setFixedWidth(120)
        for i in range(3):
            self.table_P.setRowHeight(i, 40)

        self.table_pi0.setHorizontalHeaderLabels(["π₀"])
        self.table_pi0.setVerticalHeaderLabels(self.states)

        h_header_pi0 = self.table_pi0.horizontalHeader()
        v_header_pi0 = self.table_pi0.verticalHeader()

        h_header_pi0.setFixedHeight(50)
        v_header_pi0.setFixedWidth(120)

        for i in range(3):
            self.table_pi0.setRowHeight(i, 40)
        self.table_pi0.setColumnWidth(0, 100)

        self.footer_msg.setText("Estados aplicados correctamente")





    # Lectura de tablas
    def _read_P(self):
        P = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                item = self.table_P.item(i, j)
                try:
                    P[i, j] = float(item.text()) if item else 0.0
                except Exception:
                    P[i, j] = 0.0
        return P

    def _read_pi0(self):
        v = np.zeros((3, 1))
        for i in range(3):
            item = self.table_pi0.item(i, 0)
            try:
                v[i, 0] = float(item.text()) if item else 0.0
            except Exception:
                v[i, 0] = 0.0
        return v.T  # devuelve como vector fila (1x3) para cálculos


    # Acciones
    def calculate(self):
        try:
            n = int(self.n_input.text())
            if n < 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Error", "n debe ser un entero no negativo.")
            return

        P = self._read_P()
        pi0 = self._read_pi0()

        if not validate_matrix(P):
            msg = QMessageBox(self)
            msg.setWindowTitle("Matriz no válida")
            msg.setText("Cada fila de P debe sumar 1.\n¿Deseas normalizar automáticamente por fila?")

            yes_btn = msg.addButton(QMessageBox.Yes)
            no_btn = msg.addButton(QMessageBox.No)

            yes_btn.setStyleSheet("background-color: #2ecc71; color: white; padding: 6px; border-radius: 4px;")
            no_btn.setStyleSheet("background-color: #e74c3c; color: white; padding: 6px; border-radius: 4px;")

            msg.exec_()
            choice = msg.clickedButton()

            if choice == yes_btn:
                P = normalize_rows_if_needed(P)
                for i in range(3):
                    for j in range(3):
                        self.table_P.item(i, j).setText(f"{P[i,j]:.6f}")
            else:
                return

        if not np.isclose(pi0.sum(), 1.0):
            QMessageBox.warning(self, "Error", "La suma de π₀ debe ser 1.")
            return

        Pn = compute_transition(P, n)
        pi_n = compute_final_distribution(pi0, Pn)

        dlg = ResultsDialog(self.states, Pn, pi_n)
        dlg.exec()

    def visualize(self):
        P = self._read_P()
        if not validate_matrix(P):
            QMessageBox.warning(self, "Error", "Matriz inválida. Cada fila debe sumar 1.")
            return
        draw_automaton(self.states, P)

    def clear_all(self):
        self._fill_default_P()
        self._fill_default_pi0()
        self.state1.setText("Activo")
        self.state2.setText("Sobrecargado")
        self.state3.setText("Caído")
        self.apply_states()
        self.n_input.setText("3")
        self.footer_msg.setText("Formulario restablecido.")

    def show_help(self):
        HelpDialog().exec()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MarkovWindow()
    w.show()
    sys.exit(app.exec())
