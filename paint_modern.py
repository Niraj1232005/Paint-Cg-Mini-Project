import sys
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QToolBar,
    QStatusBar,
    QColorDialog,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QLabel,
    QSlider,
    QToolButton,
    QMenu,
    QDockWidget,
    QScrollArea,
    QPushButton,
    QButtonGroup,
    QFrame,
    QSizePolicy,
)
from PyQt6.QtCore import Qt, QPoint, QRect, QSize, pyqtSignal, QTimer
from PyQt6.QtGui import (
    QImage,
    QPainter,
    QPen,
    QColor,
    QBrush,
    QPixmap,
    QPainterPath,
    QAction,
    QIcon,
    QFont,
    QPalette,
    QCursor,
    QPolygon,
    QKeySequence,
)
from PIL import Image
import numpy as np
from collections import deque
from pathlib import Path


class DrawingCanvas(QWidget):
    """High-performance drawing canvas with GPU acceleration"""

    def __init__(self, width=2400, height=1800):
        super().__init__()

        # Canvas settings
        self.canvas_width = width
        self.canvas_height = height

        # Create QImage for drawing (GPU-backed)
        self.image = QImage(
            self.canvas_width, self.canvas_height, QImage.Format.Format_RGB32
        )
        self.image.fill(Qt.GlobalColor.white)

        # Drawing state
        self.drawing = False
        self.last_point = QPoint()
        self.current_tool = "brush"
        self.pen_color = QColor(0, 0, 0)
        self.fill_color = QColor(255, 255, 255)
        self.pen_width = 3
        self.is_filled = False

        # Shape drawing
        self.start_point = None
        self.temp_image = None

        # Selection
        self.selection_rect = None
        self.selection_image = None
        self.selection_start = None

        # Polygon
        self.polygon_points = []

        # Undo/Redo
        self.undo_stack = deque(maxlen=50)
        self.redo_stack = deque(maxlen=50)
        self.save_state()

        # Widget settings
        self.setMinimumSize(self.canvas_width, self.canvas_height)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def save_state(self):
        """Save current state for undo"""
        self.undo_stack.append(self.image.copy())
        self.redo_stack.clear()

    def undo(self):
        """Undo last action"""
        if len(self.undo_stack) > 1:
            self.redo_stack.append(self.undo_stack.pop())
            self.image = self.undo_stack[-1].copy()
            self.update()
            return True
        return False

    def redo(self):
        """Redo last undone action"""
        if self.redo_stack:
            state = self.redo_stack.pop()
            self.undo_stack.append(state)
            self.image = state.copy()
            self.update()
            return True
        return False

    def clear_canvas(self):
        """Clear the entire canvas"""
        self.image.fill(Qt.GlobalColor.white)
        self.save_state()
        self.update()

    def set_tool(self, tool):
        """Change current drawing tool"""
        self.current_tool = tool

        # Update cursor based on tool
        if tool == "eraser":
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif tool == "fill":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif tool == "select":
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def set_pen_color(self, color):
        """Set drawing color"""
        self.pen_color = color

    def set_fill_color(self, color):
        """Set fill color"""
        self.fill_color = color

    def set_pen_width(self, width):
        """Set pen width"""
        self.pen_width = width

    def set_fill_mode(self, filled):
        """Set whether shapes are filled"""
        self.is_filled = filled

    def paintEvent(self, event):
        """Paint the canvas"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Draw the main image
        painter.drawImage(0, 0, self.image)

        # Draw temporary shape preview
        if self.temp_image:
            painter.drawImage(0, 0, self.temp_image)

        # Draw selection rectangle
        if self.selection_rect:
            pen = QPen(Qt.GlobalColor.blue, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.selection_rect)

    def mousePressEvent(self, event):
        """Handle mouse press"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.last_point = event.pos()
            self.start_point = event.pos()

            if self.current_tool == "fill":
                self.flood_fill(event.pos())
            elif self.current_tool == "text":
                self.prompt_text(event.pos())
            elif self.current_tool == "polygon":
                self.polygon_points.append(event.pos())
            elif self.current_tool == "select":
                self.selection_start = event.pos()

    def prompt_text(self, pos):
        """Prompt for text input"""
        from PyQt6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(None, "Add Text", "Enter text:")
        if ok and text:
            font_size = max(16, self.pen_width * 4)
            self.add_text(text, pos, font_size)

    def mouseMoveEvent(self, event):
        """Handle mouse move"""
        if self.drawing and event.buttons() & Qt.MouseButton.LeftButton:
            current_point = event.pos()

            if self.current_tool == "brush":
                self.draw_line(
                    self.last_point, current_point, self.pen_color, self.pen_width
                )
                self.last_point = current_point
                self.update()

            elif self.current_tool == "pencil":
                self.draw_line(self.last_point, current_point, self.pen_color, 1)
                self.last_point = current_point
                self.update()

            elif self.current_tool == "eraser":
                self.draw_line(
                    self.last_point,
                    current_point,
                    Qt.GlobalColor.white,
                    self.pen_width * 2,
                )
                self.last_point = current_point
                self.update()

            elif self.current_tool == "spray":
                self.spray_paint(current_point)
                self.update()

            elif self.current_tool in ["line", "rectangle", "circle", "rounded_rect"]:
                self.draw_temp_shape(self.start_point, current_point)

            elif self.current_tool == "select":
                self.selection_rect = QRect(
                    self.selection_start, current_point
                ).normalized()
                self.update()

    def mouseReleaseEvent(self, event):
        """Handle mouse release"""
        if event.button() == Qt.MouseButton.LeftButton and self.drawing:
            current_point = event.pos()

            if self.current_tool in ["line", "rectangle", "circle", "rounded_rect"]:
                self.draw_final_shape(self.start_point, current_point)
                self.temp_image = None
                self.save_state()

            elif self.current_tool in ["brush", "pencil", "eraser", "spray"]:
                self.save_state()

            elif self.current_tool == "select":
                if self.selection_rect:
                    self.selection_rect = QRect(
                        self.selection_start, current_point
                    ).normalized()
                    self.update()

            self.drawing = False

    def mouseDoubleClickEvent(self, event):
        """Handle double click - finish polygon"""
        if self.current_tool == "polygon" and len(self.polygon_points) >= 3:
            self.finalize_polygon()

    def draw_line(self, start, end, color, width):
        """Draw a line on the canvas"""
        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(
            color,
            width,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.drawLine(start, end)

    def spray_paint(self, center):
        """Spray paint effect"""
        import random

        painter = QPainter(self.image)
        pen = QPen(self.pen_color, 1)
        painter.setPen(pen)

        for _ in range(20):
            offset_x = random.randint(-self.pen_width * 3, self.pen_width * 3)
            offset_y = random.randint(-self.pen_width * 3, self.pen_width * 3)
            point = QPoint(center.x() + offset_x, center.y() + offset_y)
            painter.drawPoint(point)

    def draw_temp_shape(self, start, end):
        """Draw temporary shape preview"""
        self.temp_image = self.image.copy()
        painter = QPainter(self.temp_image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(self.pen_color, self.pen_width)
        painter.setPen(pen)

        if self.is_filled:
            brush = QBrush(self.fill_color)
            painter.setBrush(brush)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if self.current_tool == "line":
            painter.drawLine(start, end)
        elif self.current_tool == "rectangle":
            rect = QRect(start, end).normalized()
            painter.drawRect(rect)
        elif self.current_tool == "circle":
            rect = QRect(start, end).normalized()
            painter.drawEllipse(rect)
        elif self.current_tool == "rounded_rect":
            rect = QRect(start, end).normalized()
            painter.drawRoundedRect(rect, 20, 20)

        self.update()

    def draw_final_shape(self, start, end):
        """Draw final shape on canvas"""
        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(self.pen_color, self.pen_width)
        painter.setPen(pen)

        if self.is_filled:
            brush = QBrush(self.fill_color)
            painter.setBrush(brush)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if self.current_tool == "line":
            painter.drawLine(start, end)
        elif self.current_tool == "rectangle":
            rect = QRect(start, end).normalized()
            painter.drawRect(rect)
        elif self.current_tool == "circle":
            rect = QRect(start, end).normalized()
            painter.drawEllipse(rect)
        elif self.current_tool == "rounded_rect":
            rect = QRect(start, end).normalized()
            painter.drawRoundedRect(rect, 20, 20)

        self.update()

    def finalize_polygon(self):
        """Draw polygon from collected points"""
        if len(self.polygon_points) < 3:
            return

        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(self.pen_color, self.pen_width)
        painter.setPen(pen)

        if self.is_filled:
            brush = QBrush(self.fill_color)
            painter.setBrush(brush)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)

        polygon = QPolygon(self.polygon_points)
        painter.drawPolygon(polygon)

        self.polygon_points = []
        self.save_state()
        self.update()

    def flood_fill(self, pos):
        """Flood fill algorithm"""
        if not (0 <= pos.x() < self.canvas_width and 0 <= pos.y() < self.canvas_height):
            return

        # Get target color
        target_color = self.image.pixelColor(pos.x(), pos.y())
        fill_color = self.pen_color

        if target_color == fill_color:
            return

        # BFS flood fill
        queue = deque([pos])
        visited = set()

        while queue and len(visited) < 100000:  # Limit for performance
            current = queue.popleft()
            x, y = current.x(), current.y()

            if (x, y) in visited:
                continue
            if not (0 <= x < self.canvas_width and 0 <= y < self.canvas_height):
                continue

            if self.image.pixelColor(x, y) != target_color:
                continue

            visited.add((x, y))
            self.image.setPixelColor(x, y, fill_color)

            # Add neighbors
            queue.append(QPoint(x + 1, y))
            queue.append(QPoint(x - 1, y))
            queue.append(QPoint(x, y + 1))
            queue.append(QPoint(x, y - 1))

        self.save_state()
        self.update()

    def add_text(self, text, pos, font_size=16):
        """Add text to canvas"""
        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        font = QFont("Arial", font_size)
        painter.setFont(font)
        painter.setPen(self.pen_color)
        painter.drawText(pos, text)

        self.save_state()
        self.update()

    def cut_selection(self):
        """Cut selected area"""
        if self.selection_rect:
            self.copy_selection()
            painter = QPainter(self.image)
            painter.fillRect(self.selection_rect, Qt.GlobalColor.white)
            self.selection_rect = None
            self.save_state()
            self.update()

    def copy_selection(self):
        """Copy selected area"""
        if self.selection_rect:
            self.selection_image = self.image.copy(self.selection_rect)

    def paste_selection(self):
        """Paste from clipboard"""
        if self.selection_image:
            painter = QPainter(self.image)
            painter.drawImage(50, 50, self.selection_image)
            self.save_state()
            self.update()

    def delete_selection(self):
        """Delete selected area"""
        if self.selection_rect:
            painter = QPainter(self.image)
            painter.fillRect(self.selection_rect, Qt.GlobalColor.white)
            self.selection_rect = None
            self.save_state()
            self.update()

    def select_all(self):
        """Select entire canvas"""
        self.selection_rect = QRect(0, 0, self.canvas_width, self.canvas_height)
        self.update()

    def flip_horizontal(self):
        """Flip image horizontally"""
        self.image = self.image.mirrored(True, False)
        self.save_state()
        self.update()

    def flip_vertical(self):
        """Flip image vertically"""
        self.image = self.image.mirrored(False, True)
        self.save_state()
        self.update()

    def rotate_90(self):
        """Rotate image 90 degrees"""
        transform = self.image.transformed(
            self.image.trueMatrix(0, 0, 1, 0, 0, 1, 90, 0, 0)
        )
        self.image = transform
        self.save_state()
        self.update()

    def get_qimage(self):
        """Get the canvas as QImage"""
        return self.image

    def set_qimage(self, qimage):
        """Set canvas from QImage"""
        self.image = qimage
        self.canvas_width = qimage.width()
        self.canvas_height = qimage.height()
        self.setMinimumSize(self.canvas_width, self.canvas_height)
        self.save_state()
        self.update()


class ModernPaint(QMainWindow):
    """Modern Paint Application with PyQt6"""

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Leo - Untitled")

        # File tracking
        self.current_file = None
        self.is_modified = False

        # Apply modern styling
        self.apply_modern_style()

        # Setup UI
        self.setup_ui()

        # Set reasonable window size (not maximized to avoid multi-monitor issues)
        self.resize(1400, 900)
        self.center_window()

    def apply_modern_style(self):
        """Apply system native styling - no custom styles"""
        # Use native system theme - works on Windows 11, macOS, Linux
        # Qt will automatically use the system fonts and colors
        self.font = QFont("Inter")
        pass

    def setup_ui(self):
        """Setup the user interface"""
        # Create central widget with scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(False)

        self.canvas = DrawingCanvas(2400, 1800)
        scroll.setWidget(self.canvas)

        self.setCentralWidget(scroll)

        # Create single unified toolbar (no menu bar)
        self.create_toolbar()

        # Create tool palette dock
        self.create_tool_dock()

        # Create color palette dock
        self.create_color_dock()

        # Create status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Setup coordinate tracking
        self.canvas.setMouseTracking(True)
        self.canvas.installEventFilter(self)

    def create_toolbar(self):
        """Create unified toolbar with all features"""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(20, 20))
        self.addToolBar(toolbar)

        # Get the standard icon provider
        style = self.style()

        # File operations
        new_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_FileIcon), "New", self
        )
        new_action.setShortcut(QKeySequence.StandardKey.New)
        new_action.triggered.connect(self.new_file)
        toolbar.addAction(new_action)

        open_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DirOpenIcon), "Open", self
        )
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_file)
        toolbar.addAction(open_action)

        save_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DialogSaveButton), "Save", self
        )
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.save_file)
        toolbar.addAction(save_action)

        save_as_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DriveFDIcon), "Save As", self
        )
        save_as_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        save_as_action.triggered.connect(self.save_as_file)
        toolbar.addAction(save_as_action)

        toolbar.addSeparator()

        # Edit operations
        undo_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_ArrowBack), "Undo", self
        )
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self.undo)
        toolbar.addAction(undo_action)

        redo_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_ArrowForward), "Redo", self
        )
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        redo_action.triggered.connect(self.redo)
        toolbar.addAction(redo_action)

        toolbar.addSeparator()

        # Clipboard operations
        cut_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DialogDiscardButton), "Cut", self
        )
        cut_action.setShortcut(QKeySequence.StandardKey.Cut)
        cut_action.triggered.connect(self.cut)
        toolbar.addAction(cut_action)

        copy_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_FileDialogDetailedView),
            "Copy",
            self,
        )
        copy_action.setShortcut(QKeySequence.StandardKey.Copy)
        copy_action.triggered.connect(self.copy)
        toolbar.addAction(copy_action)

        paste_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_FileDialogNewFolder),
            "Paste",
            self,
        )
        paste_action.setShortcut(QKeySequence.StandardKey.Paste)
        paste_action.triggered.connect(self.paste)
        toolbar.addAction(paste_action)

        toolbar.addSeparator()

        # Image transformations
        flip_h_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_BrowserReload), "Flip H", self
        )
        flip_h_action.setToolTip("Flip Horizontal")
        flip_h_action.triggered.connect(self.canvas.flip_horizontal)
        toolbar.addAction(flip_h_action)

        flip_v_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_BrowserStop), "Flip V", self
        )
        flip_v_action.setToolTip("Flip Vertical")
        flip_v_action.triggered.connect(self.canvas.flip_vertical)
        toolbar.addAction(flip_v_action)

        rotate_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DialogResetButton),
            "Rotate 90°",
            self,
        )
        rotate_action.triggered.connect(self.canvas.rotate_90)
        toolbar.addAction(rotate_action)

        toolbar.addSeparator()

        # Select All
        select_all_action = QAction(
            style.standardIcon(style.StandardPixmap.SP_DialogYesButton),
            "Select All",
            self,
        )
        select_all_action.setShortcut(QKeySequence.StandardKey.SelectAll)
        select_all_action.triggered.connect(self.select_all)
        toolbar.addAction(select_all_action)

    def create_tool_dock(self):
        """Create tools dock widget"""
        dock = QDockWidget("Tools", self)
        dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )

        widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(2)
        layout.setContentsMargins(8, 8, 8, 8)

        # Tool buttons
        self.tool_group = QButtonGroup()
        tools = [
            ("Select", "select"),
            ("Brush", "brush"),
            ("Pencil", "pencil"),
            ("Eraser", "eraser"),
            ("Fill", "fill"),
            ("Line", "line"),
            ("Rectangle", "rectangle"),
            ("Circle", "circle"),
            ("Round Rect", "rounded_rect"),
            ("Polygon", "polygon"),
            ("Spray", "spray"),
        ]

        for name, tool in tools:
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, t=tool: self.select_tool(t))
            self.tool_group.addButton(btn)
            layout.addWidget(btn)

            if tool == "brush":
                btn.setChecked(True)

        # Brush size slider
        layout.addSpacing(10)
        size_label = QLabel("Brush Size:")
        layout.addWidget(size_label)

        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setMinimum(1)
        self.size_slider.setMaximum(20)
        self.size_slider.setValue(3)
        self.size_slider.valueChanged.connect(self.change_brush_size)
        layout.addWidget(self.size_slider)

        self.size_value_label = QLabel("3 px")
        layout.addWidget(self.size_value_label)

        # Fill checkbox
        layout.addSpacing(5)
        self.fill_checkbox = QPushButton("Fill Shapes")
        self.fill_checkbox.setCheckable(True)
        self.fill_checkbox.toggled.connect(self.toggle_fill)
        layout.addWidget(self.fill_checkbox)

        layout.addStretch()
        widget.setLayout(layout)
        dock.setWidget(widget)

        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

    def create_color_dock(self):
        """Create color palette dock"""
        dock = QDockWidget("Colors", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )

        widget = QWidget()
        layout = QHBoxLayout()  # Changed to horizontal main layout
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(15)

        # Left side: Current colors
        colors_container = QWidget()
        colors_vlayout = QVBoxLayout()
        colors_vlayout.setContentsMargins(0, 0, 0, 0)
        colors_vlayout.setSpacing(3)

        # Title for colors section
        colors_title = QLabel("Current")
        colors_vlayout.addWidget(colors_title)

        # Primary and secondary colors in horizontal layout
        colors_hlayout = QHBoxLayout()
        colors_hlayout.setSpacing(8)

        # Primary color
        primary_container = QWidget()
        primary_layout = QVBoxLayout()
        primary_layout.setContentsMargins(0, 0, 0, 0)
        primary_layout.setSpacing(1)

        primary_label = QLabel("Stroke")
        primary_layout.addWidget(primary_label)

        self.primary_color_btn = QPushButton()
        self.primary_color_btn.setFixedSize(45, 30)
        palette = self.primary_color_btn.palette()
        palette.setColor(QPalette.ColorRole.Button, QColor("#000000"))
        self.primary_color_btn.setPalette(palette)
        self.primary_color_btn.clicked.connect(self.choose_primary_color)
        primary_layout.addWidget(self.primary_color_btn)
        primary_container.setLayout(primary_layout)
        colors_hlayout.addWidget(primary_container)

        # Secondary color
        secondary_container = QWidget()
        secondary_layout = QVBoxLayout()
        secondary_layout.setContentsMargins(0, 0, 0, 0)
        secondary_layout.setSpacing(1)

        secondary_label = QLabel("Fill")
        secondary_layout.addWidget(secondary_label)

        self.secondary_color_btn = QPushButton()
        self.secondary_color_btn.setFixedSize(45, 30)
        palette = self.secondary_color_btn.palette()
        palette.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
        self.secondary_color_btn.setPalette(palette)
        self.secondary_color_btn.clicked.connect(self.choose_secondary_color)
        secondary_layout.addWidget(self.secondary_color_btn)
        secondary_container.setLayout(secondary_layout)
        colors_hlayout.addWidget(secondary_container)

        colors_vlayout.addLayout(colors_hlayout)
        colors_container.setLayout(colors_vlayout)
        layout.addWidget(colors_container)

        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFixedWidth(2)
        layout.addWidget(separator)

        # Right side: Color palette
        palette_container = QWidget()
        palette_vlayout = QVBoxLayout()
        palette_vlayout.setContentsMargins(0, 0, 0, 0)
        palette_vlayout.setSpacing(3)

        palette_label = QLabel("Swatches")
        palette_vlayout.addWidget(palette_label)

        # Color swatches in compact horizontal layout
        palette_hlayout = QHBoxLayout()
        palette_hlayout.setSpacing(2)
        palette_hlayout.setContentsMargins(0, 0, 0, 0)

        colors = [
            "#000000",
            "#2C2C2E",
            "#48484A",
            "#636366",
            "#8E8E93",
            "#AEAEB2",
            "#C7C7CC",
            "#D1D1D6",
            "#E5E5EA",
            "#F2F2F7",
            "#FFFFFF",
            "#007AFF",
            "#5856D6",
            "#AF52DE",
            "#FF2D55",
            "#FF3B30",
            "#FF9500",
            "#FFCC00",
            "#34C759",
            "#00C7BE",
            "#30B0C7",
            "#32ADE6",
        ]

        for color in colors:
            btn = QPushButton()
            btn.setFixedSize(24, 24)
            palette = btn.palette()
            palette.setColor(QPalette.ColorRole.Button, QColor(color))
            btn.setPalette(palette)
            btn.setAutoFillBackground(True)
            btn.clicked.connect(lambda checked, c=color: self.set_primary_color(c))
            palette_hlayout.addWidget(btn)

        palette_vlayout.addLayout(palette_hlayout)
        palette_container.setLayout(palette_vlayout)
        layout.addWidget(palette_container)

        layout.addStretch()

        widget.setLayout(layout)
        widget.setMinimumHeight(80)
        widget.setMaximumHeight(80)
        dock.setWidget(widget)

        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)

    def select_tool(self, tool):
        """Select a drawing tool"""
        self.canvas.set_tool(tool)
        self.status_bar.showMessage(f"Tool: {tool.replace('_', ' ').title()}")

    def change_brush_size(self, value):
        """Change brush size"""
        self.canvas.set_pen_width(value)
        self.size_value_label.setText(f"{value} px")

    def toggle_fill(self, checked):
        """Toggle shape fill"""
        self.canvas.set_fill_mode(checked)

    def choose_primary_color(self):
        """Choose primary (stroke) color"""
        color = QColorDialog.getColor()
        if color.isValid():
            self.set_primary_color(color.name())

    def choose_secondary_color(self):
        """Choose secondary (fill) color"""
        color = QColorDialog.getColor()
        if color.isValid():
            self.set_secondary_color(color.name())

    def set_primary_color(self, color):
        """Set primary color"""
        self.canvas.set_pen_color(QColor(color))
        palette = self.primary_color_btn.palette()
        palette.setColor(QPalette.ColorRole.Button, QColor(color))
        self.primary_color_btn.setPalette(palette)

    def set_secondary_color(self, color):
        """Set secondary color"""
        self.canvas.set_fill_color(QColor(color))
        palette = self.secondary_color_btn.palette()
        palette.setColor(QPalette.ColorRole.Button, QColor(color))
        self.secondary_color_btn.setPalette(palette)

    def new_file(self):
        """Create new file"""
        if self.is_modified:
            reply = QMessageBox.question(
                self,
                "Save Changes?",
                "Do you want to save changes?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.save_file()
            elif reply == QMessageBox.StandardButton.Cancel:
                return

        self.canvas.clear_canvas()
        self.current_file = None
        self.is_modified = False
        self.setWindowTitle("Leo - Untitled")
        self.status_bar.showMessage("New file created")

    def open_file(self):
        """Open image file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*.*)"
        )

        if file_path:
            qimage = QImage(file_path)
            if not qimage.isNull():
                self.canvas.set_qimage(qimage)
                self.current_file = file_path
                self.is_modified = False
                self.setWindowTitle(f"Leo - {Path(file_path).name}")
                self.status_bar.showMessage(f"Opened: {file_path}")

    def save_file(self):
        """Save current file"""
        if self.current_file:
            self.canvas.get_qimage().save(self.current_file)
            self.is_modified = False
            self.status_bar.showMessage(f"Saved: {self.current_file}")
        else:
            self.save_as_file()

    def save_as_file(self):
        """Save file as"""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp);;All Files (*.*)",
        )

        if file_path:
            self.canvas.get_qimage().save(file_path)
            self.current_file = file_path
            self.is_modified = False
            self.setWindowTitle(f"Leo - {Path(file_path).name}")
            self.status_bar.showMessage(f"Saved: {file_path}")

    def undo(self):
        """Undo last action"""
        if self.canvas.undo():
            self.status_bar.showMessage("Undo")

    def redo(self):
        """Redo last action"""
        if self.canvas.redo():
            self.status_bar.showMessage("Redo")

    def cut(self):
        """Cut selection"""
        self.canvas.cut_selection()
        self.status_bar.showMessage("Cut")

    def copy(self):
        """Copy selection"""
        self.canvas.copy_selection()
        self.status_bar.showMessage("Copy")

    def paste(self):
        """Paste from clipboard"""
        self.canvas.paste_selection()
        self.status_bar.showMessage("Paste")

    def select_all(self):
        """Select all"""
        self.canvas.select_all()
        self.status_bar.showMessage("Selected all")

    def center_window(self):
        """Center the window on screen"""
        frame_geometry = self.frameGeometry()
        screen = self.screen().availableGeometry().center()
        frame_geometry.moveCenter(screen)
        self.move(frame_geometry.topLeft())

    def eventFilter(self, obj, event):
        """Event filter for coordinate tracking"""
        if obj == self.canvas and event.type() == event.Type.MouseMove:
            pos = event.pos()
            self.status_bar.showMessage(f"Position: ({pos.x()}, {pos.y()})")
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        """Handle window close"""
        if self.is_modified:
            reply = QMessageBox.question(
                self,
                "Save Changes?",
                "Do you want to save changes before closing?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.save_file()
                event.accept()
            elif reply == QMessageBox.StandardButton.No:
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)

    # Set application properties
    app.setApplicationName("Leo - Modern Paint")
    app.setOrganizationName("VIT")

    # Create and show main window
    window = ModernPaint()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
