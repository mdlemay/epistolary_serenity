"""Main PySide6 window for the Year-in-Review Photo Collage application."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSettings, QSignalBlocker, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QCloseEvent, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.clustering import (
    auto_select_suggested_photos,
    cluster_activities,
    compute_uniform_quotas,
    detect_available_years,
    filter_photos_by_year,
)
from app.collage_project import PROJECT_FILTER, CollageProject
from app.layout_engine import compute_two_page_layout
from app.layout_refinement import RefinementResult, SubjectSizeCache, refine_collage_layout
from app.models import (
    ActivityCluster,
    ClusterSettings,
    CollageConfig,
    OllamaSettings,
    PhotoItem,
    PlacedPhoto,
)
from app.ollama_ai import (
    analyze_clusters_with_ollama,
    list_ollama_models,
    normalize_host_url,
)
from app.platform_support import default_save_dir, ui_font_family
from app.pptx_exporter import export_collage_pptx
from app.scanner import scan_photo_folders
from app.ui.caption_preview import CaptionPreviewWidget
from app.ui.photo_grid import PhotoGridWidget, ThumbnailStore


class ScanWorker(QThread):
    """Background worker to scan one or more photo folders and extract EXIF/GPS metadata."""

    progress = Signal(int, int, str)
    finished_scan = Signal(list, bool)  # (photos, merge_existing)
    failed = Signal(str)

    def __init__(
        self,
        folders: list[Path],
        recursive: bool = True,
        exclude_paths: Optional[set[Path]] = None,
        merge_existing: bool = False,
    ) -> None:
        super().__init__()
        self.folders = folders
        self.recursive = recursive
        self.exclude_paths = exclude_paths
        self.merge_existing = merge_existing

    def run(self) -> None:
        try:
            photos = scan_photo_folders(
                self.folders,
                recursive=self.recursive,
                progress_cb=lambda cur, tot, p: self.progress.emit(cur, tot, p.name),
                exclude_paths=self.exclude_paths,
            )
            self.finished_scan.emit(photos, self.merge_existing)
        except Exception as exc:
            self.failed.emit(str(exc))


class PhotoFoldersDialog(QDialog):
    """Dialog for adding, viewing, and removing multiple source photo folders."""

    def __init__(self, folders: list[Path], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Photo Folders")
        self.setMinimumSize(480, 300)
        self._folders: list[Path] = list(folders)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Photos will be scanned recursively from all folders listed below:"))

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        for folder in self._folders:
            self.list_widget.addItem(str(folder))
        layout.addWidget(self.list_widget, stretch=1)

        btn_row = QHBoxLayout()
        btn_add = QPushButton("Add Folder...")
        btn_add.clicked.connect(self._add_folder)
        btn_row.addWidget(btn_add)

        btn_remove = QPushButton("Remove Selected")
        btn_remove.clicked.connect(self._remove_selected)
        btn_row.addWidget(btn_remove)

        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self._clear_all)
        btn_row.addWidget(btn_clear)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add Photo Folder")
        if not folder:
            return
        resolved = Path(folder).resolve()
        if resolved not in self._folders:
            self._folders.append(resolved)
            self.list_widget.addItem(str(resolved))

    def _remove_selected(self) -> None:
        selected_rows = sorted(
            {self.list_widget.row(item) for item in self.list_widget.selectedItems()},
            reverse=True,
        )
        for row in selected_rows:
            self.list_widget.takeItem(row)
            del self._folders[row]

    def _clear_all(self) -> None:
        self.list_widget.clear()
        self._folders.clear()

    def get_folders(self) -> list[Path]:
        return list(self._folders)


class ExportWorker(QThread):
    """Background worker to build and save the 2-slide 8.5x11 PPTX collage."""

    progress = Signal(int, int, str)
    finished_export = Signal(str, int, str)
    failed = Signal(str)

    def __init__(
        self,
        selected_items: list[tuple[PhotoItem, str]],
        output_path: Path,
        config: CollageConfig,
        layout: Optional[list[PlacedPhoto]] = None,
        *,
        layout_name: str,
    ) -> None:
        super().__init__()
        self.selected_items = selected_items
        self.output_path = output_path
        self.config = config
        self.layout = layout
        self.layout_name = layout_name

    def run(self) -> None:
        try:
            placed = export_collage_pptx(
                self.selected_items,
                self.output_path,
                config=self.config,
                progress_cb=lambda cur, tot, name: self.progress.emit(cur, tot, name),
                layout=self.layout,
            )
            self.finished_export.emit(str(self.output_path), len(placed), self.layout_name)
        except Exception as exc:
            self.failed.emit(str(exc))


class LayoutRefinementWorker(QThread):
    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self, selected: list[tuple[PhotoItem, str]], config: CollageConfig,
        settings: OllamaSettings, cache: SubjectSizeCache,
    ) -> None:
        super().__init__()
        self.selected = selected
        self.config = config
        self.settings = settings
        self.cache = cache
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            result = refine_collage_layout(
                self.selected, self.config, self.settings, cache=self.cache,
                cancel_event=self.cancel_event, progress=self.progress.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(result)


class ClusterSettingsDialog(QDialog):
    """Dialog for tuning spatiotemporal clustering sensitivity and top-activity count."""

    def __init__(self, settings: ClusterSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Activity Clustering Settings")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.eps_hours_spin = QDoubleSpinBox()
        self.eps_hours_spin.setRange(1.0, 240.0)
        self.eps_hours_spin.setSuffix(" hours")
        self.eps_hours_spin.setValue(settings.eps_hours)
        form.addRow("Max time gap within an activity:", self.eps_hours_spin)

        self.eps_km_spin = QDoubleSpinBox()
        self.eps_km_spin.setRange(0.5, 500.0)
        self.eps_km_spin.setSuffix(" km")
        self.eps_km_spin.setValue(settings.eps_km)
        form.addRow("Max GPS distance radius:", self.eps_km_spin)

        self.min_samples_spin = QSpinBox()
        self.min_samples_spin.setRange(1, 20)
        self.min_samples_spin.setValue(settings.min_samples)
        form.addRow("Min photos per activity:", self.min_samples_spin)

        self.max_top_spin = QSpinBox()
        self.max_top_spin.setRange(1, 50)
        self.max_top_spin.setValue(settings.max_top_activities)
        form.addRow("Top activities enabled by default:", self.max_top_spin)

        self.include_other_chk = QCheckBox("Include 'Other Moments' bucket for single photos")
        self.include_other_chk.setChecked(settings.include_other_bucket)
        form.addRow("", self.include_other_chk)

        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_settings(self) -> ClusterSettings:
        return ClusterSettings(
            eps_hours=self.eps_hours_spin.value(),
            eps_km=self.eps_km_spin.value(),
            min_samples=self.min_samples_spin.value(),
            max_top_activities=self.max_top_spin.value(),
            include_other_bucket=self.include_other_chk.isChecked(),
        )


class OllamaWorker(QThread):
    """Background worker that runs local CPU prefiltering + remote Ollama vision analysis."""

    progress = Signal(int, int, str)
    photo_scored = Signal(object, object)  # (ActivityCluster, PhotoItem)
    cluster_updated = Signal(object)  # (ActivityCluster)
    finished_ai = Signal(list, bool)  # (ranked_clusters, was_cancelled)
    failed = Signal(str)

    def __init__(
        self,
        clusters: list[ActivityCluster],
        settings: OllamaSettings,
    ) -> None:
        super().__init__()
        self.clusters = clusters
        self.settings = settings
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            ranked = analyze_clusters_with_ollama(
                self.clusters,
                self.settings,
                progress_cb=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                cancel_event=self.cancel_event,
                on_photo_scored=lambda c, p: self.photo_scored.emit(c, p),
                on_cluster_updated=lambda c: self.cluster_updated.emit(c),
            )
            self.finished_ai.emit(ranked, self.cancel_event.is_set())
        except Exception as exc:
            self.failed.emit(str(exc))


class OllamaDialog(QDialog):
    """Dialog to configure remote Ollama vision-model analysis and local prefiltering."""

    def __init__(self, settings: OllamaSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI Activity Naming & Photo Ranking (Ollama)")
        self.setMinimumWidth(500)
        self.run_requested = False

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        ollama_hdr = QLabel("Remote Ollama Vision Model")
        ollama_hdr.setStyleSheet("font-weight: 600; font-size: 12px; color: #1e293b;")
        layout.addWidget(ollama_hdr)

        form = QFormLayout()
        host_row = QHBoxLayout()
        self.host_edit = QLineEdit(settings.host_url)
        self.host_edit.setPlaceholderText("http://192.168.1.50:11434")
        host_row.addWidget(self.host_edit, stretch=1)

        self.btn_fetch = QPushButton("Fetch Models")
        self.btn_fetch.clicked.connect(self._fetch_models)
        host_row.addWidget(self.btn_fetch)
        form.addRow("Ollama Host URL:", host_row)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        if settings.model:
            self.model_combo.addItem(settings.model)
            self.model_combo.setCurrentText(settings.model)
        if self.model_combo.lineEdit() is not None:
            self.model_combo.lineEdit().setPlaceholderText("Fetch models or enter a model name")
        form.addRow("Vision Model:", self.model_combo)

        self.deep_limit_spin = QSpinBox()
        self.deep_limit_spin.setRange(0, 500)
        self.deep_limit_spin.setSpecialValueText("All prefiltered photos")
        self.deep_limit_spin.setValue(settings.max_photos_per_cluster)
        self.deep_limit_spin.setToolTip(
            "0 = feed every photo that survives burst deduplication & quality prefiltering into Ollama"
        )
        form.addRow("Max photos scored / activity:", self.deep_limit_spin)
        layout.addLayout(form)

        self.conn_status = QLabel(
            "Fetch models from the Ollama host, then choose one installed there."
        )
        self.conn_status.setWordWrap(True)
        self.conn_status.setStyleSheet("font-size: 11px; color: #475569;")
        layout.addWidget(self.conn_status)

        self.chk_local_pre = QCheckBox(
            "Local fast prefilter (deduplicate burst shots & drop blurry/dark photos on CPU first)"
        )
        self.chk_local_pre.setChecked(settings.enable_local_prefilter)
        layout.addWidget(self.chk_local_pre)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_save = QPushButton("Save Settings")
        btn_save.clicked.connect(self.accept)
        btn_row.addWidget(btn_save)

        btn_run = QPushButton("Run AI Analysis")
        btn_run.setObjectName("primaryButton")
        btn_run.clicked.connect(self._on_run_clicked)
        btn_row.addWidget(btn_run)
        layout.addLayout(btn_row)

    def _fetch_models(self) -> None:
        host = normalize_host_url(self.host_edit.text())
        self.host_edit.setText(host)
        self.btn_fetch.setEnabled(False)
        self.conn_status.setText(f"Connecting to {host}...")
        try:
            models = list_ollama_models(host, timeout_sec=8.0)
            current = self.model_combo.currentText().strip()
            self.model_combo.clear()
            for m in models:
                self.model_combo.addItem(m)
            if current:
                self.model_combo.setCurrentText(current)
            elif models:
                self.model_combo.setCurrentIndex(0)

            self.conn_status.setStyleSheet("font-size: 11px; color: #166534;")
            if models:
                self.conn_status.setText(f"Connected! Found {len(models)} model(s) on {host}.")
            else:
                self.conn_status.setText(f"Connected to {host}, but no models were found.")
        except Exception as exc:
            self.conn_status.setStyleSheet("font-size: 11px; color: #b91c1c;")
            self.conn_status.setText(str(exc))
        finally:
            self.btn_fetch.setEnabled(True)

    def _on_run_clicked(self) -> None:
        if not self.model_combo.currentText().strip():
            self.conn_status.setStyleSheet("font-size: 11px; color: #b91c1c;")
            self.conn_status.setText("Choose a vision model before running analysis.")
            return
        self.run_requested = True
        self.accept()

    def get_settings(self) -> OllamaSettings:
        return OllamaSettings(
            host_url=normalize_host_url(self.host_edit.text()),
            model=self.model_combo.currentText().strip(),
            max_photos_per_cluster=self.deep_limit_spin.value(),
            enable_local_prefilter=self.chk_local_pre.isChecked(),
        )


class MainWindow(QMainWindow):
    """Main desktop interface for building the year-in-review PPTX collage."""

    def __init__(self, initial_folders: Optional[list[Path]] = None) -> None:
        super().__init__()
        self.setWindowTitle("Year-in-Review Photo Collage (PPTX)")
        self.resize(1380, 860)

        self._folders: list[Path] = []
        self._all_photos: list[PhotoItem] = []
        self._clusters: list[ActivityCluster] = []
        self._clusters_by_id: dict[int, ActivityCluster] = {}
        self._cluster_items: dict[int, QListWidgetItem] = {}
        self._active_cluster: Optional[ActivityCluster] = None
        self._focused_photo: Optional[PhotoItem] = None
        self._cluster_settings = ClusterSettings()
        self._ollama_settings = self._load_ollama_settings()
        self._collage_config = CollageConfig()
        self._project_path: Optional[Path] = None
        self._restored_layout: Optional[list[PlacedPhoto]] = None
        self._restored_layout_key: Optional[tuple] = None
        self._scored_layout: Optional[list[PlacedPhoto]] = None
        self._scored_layout_key: Optional[tuple] = None
        self._subject_sizes: SubjectSizeCache = {}
        self._scan_worker: Optional[ScanWorker] = None
        self._ollama_worker: Optional[OllamaWorker] = None
        self._export_worker: Optional[ExportWorker] = None
        self._refinement_worker: Optional[LayoutRefinementWorker] = None
        self._refinement_key: Optional[tuple] = None
        self._ai_work_running = False
        self._updating_ui = False

        self._build_ui()
        self._apply_styles()
        self._saved_project_state = self._capture_project().to_payload()

        folders = initial_folders or []
        if folders:
            valid = [p.resolve() for p in folders if p.is_dir()]
            if valid:
                self._folders = list(dict.fromkeys(valid))
                self._update_folders_button()
                self._start_scan(self._folders)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 8)
        main_layout.setSpacing(8)

        # --- Top Toolbar ---
        toolbar = QFrame()
        toolbar.setObjectName("toolbarFrame")
        toolbar_layout = QVBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 8, 10, 8)
        toolbar_layout.setSpacing(6)
        tb_layout = QHBoxLayout()
        tb_layout.setSpacing(10)
        toolbar_layout.addLayout(tb_layout)

        self.btn_open = QPushButton("Add Folder...")
        self.btn_open.setToolTip("Add a photo folder to include in the collage")
        self.btn_open.clicked.connect(self._add_folder)
        tb_layout.addWidget(self.btn_open)

        self.btn_folders = QPushButton("Folders (0)...")
        self.btn_folders.setToolTip("View, add, or remove source photo folders")
        self.btn_folders.clicked.connect(self._manage_folders)
        tb_layout.addWidget(self.btn_folders)

        tb_layout.addWidget(QLabel("Year:"))
        self.year_combo = QComboBox()
        self.year_combo.setMinimumWidth(92)
        self.year_combo.currentIndexChanged.connect(self._on_year_changed)
        tb_layout.addWidget(self.year_combo)

        tb_layout.addWidget(QLabel("Target Photos:"))
        self.target_spin = QSpinBox()
        self.target_spin.setRange(2, 60)
        self.target_spin.setValue(self._collage_config.target_total_photos)
        self.target_spin.setToolTip("Total photos across both sides of the 8.5x11 sheet")
        self.target_spin.valueChanged.connect(self._on_target_photos_changed)
        tb_layout.addWidget(self.target_spin)

        tb_layout.addWidget(QLabel("Page:"))
        self.orient_combo = QComboBox()
        self.orient_combo.addItem("Portrait (8.5 x 11)", "portrait")
        self.orient_combo.addItem("Landscape (11 x 8.5)", "landscape")
        self.orient_combo.currentIndexChanged.connect(self._on_orientation_changed)
        tb_layout.addWidget(self.orient_combo)

        self.chk_title = QCheckBox("Include title")
        self.chk_title.setChecked(True)
        self.chk_title.setToolTip("Show a title on the front page. Turn off to give that space to photos.")
        self.chk_title.toggled.connect(self._on_title_changed)
        tb_layout.addWidget(self.chk_title)

        self.title_edit = QLineEdit("Year in Review")
        self.title_edit.setAccessibleName("Collage title")
        self.title_edit.setMinimumWidth(160)
        self.title_edit.setMaximumWidth(230)
        self.title_edit.textChanged.connect(self._on_title_changed)
        tb_layout.addWidget(self.title_edit)

        self.btn_settings = QPushButton("Cluster Settings")
        self.btn_settings.clicked.connect(self._open_cluster_settings)
        tb_layout.addWidget(self.btn_settings)

        self.btn_ai = QPushButton("AI Analyze (Ollama)...")
        self.btn_ai.setToolTip(
            "Use remote Ollama (+ optional fast prefilter) to name & rank activities and score photos for family engagement"
        )
        self.btn_ai.clicked.connect(self._open_ollama_dialog)
        self.btn_ai.setEnabled(False)
        tb_layout.addWidget(self.btn_ai)
        tb_layout.addStretch(1)

        project_buttons = QHBoxLayout()
        project_buttons.setSpacing(10)
        toolbar_layout.addLayout(project_buttons)

        self.btn_save_project = QPushButton("Save Project...")
        self.btn_save_project.setToolTip("Save picks, captions, AI results, and collage layout")
        self.btn_save_project.clicked.connect(self._save_project)
        project_buttons.addWidget(self.btn_save_project)

        self.btn_restore_project = QPushButton("Restore Project...")
        self.btn_restore_project.setToolTip("Open a saved collage project")
        self.btn_restore_project.clicked.connect(self._restore_project)
        project_buttons.addWidget(self.btn_restore_project)

        self.btn_auto_all = QPushButton("Auto-Pick Suggested")
        self.btn_auto_all.setToolTip(
            "Select top AI-scored (or evenly spaced) photos matching each activity's suggested quota"
        )
        self.btn_auto_all.clicked.connect(self._auto_pick_all)
        self.btn_auto_all.setEnabled(False)
        project_buttons.addWidget(self.btn_auto_all)

        self.btn_refine_layout = QPushButton("AI Refine Layout")
        self.btn_refine_layout.setToolTip(
            "Measure the main subject in each selected photo using your configured Ollama model, "
            "then lay out the collage so those subjects print at more similar sizes."
        )
        self.btn_refine_layout.clicked.connect(self._start_layout_refinement)
        self.btn_refine_layout.setEnabled(False)
        project_buttons.addWidget(self.btn_refine_layout)

        project_buttons.addStretch(1)

        self.toolbar_selected_badge = QLabel("Total Selected: 0 / 20")
        self.toolbar_selected_badge.setStyleSheet(
            "background-color: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; "
            "border-radius: 10px; font-weight: 600; font-size: 12px; padding: 4px 10px;"
        )
        project_buttons.addWidget(self.toolbar_selected_badge)

        self.btn_export = QPushButton("Export PPTX...")
        self.btn_export.setObjectName("primaryButton")
        self.btn_export.clicked.connect(self._export_pptx)
        self.btn_export.setEnabled(False)
        project_buttons.addWidget(self.btn_export)

        main_layout.addWidget(toolbar)

        # --- 3-Pane Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter, stretch=1)

        # Left Pane: Activity Clusters Sidebar
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        left_header = QHBoxLayout()
        lbl_clusters = QLabel("Activities")
        lbl_clusters.setStyleSheet("font-size: 13px; font-weight: 600; color: #1e293b;")
        left_header.addWidget(lbl_clusters)
        left_header.addStretch(1)
        self.total_selected_lbl = QLabel("Selected: 0 / 20")
        self.total_selected_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #2563eb;")
        left_header.addWidget(self.total_selected_lbl)
        left_layout.addLayout(left_header)

        self.activity_sort_combo = QComboBox()
        self.activity_sort_combo.setAccessibleName("Sort activities")
        self.activity_sort_combo.addItem("Rank: Highest first", "rank_high")
        self.activity_sort_combo.addItem("Rank: Lowest first", "rank_low")
        self.activity_sort_combo.addItem("Date: Oldest first", "date_old")
        self.activity_sort_combo.addItem("Date: Newest first", "date_new")
        self.activity_sort_combo.setToolTip("Sort activities by rank or by their start date")
        self.activity_sort_combo.currentIndexChanged.connect(self._populate_cluster_list)
        left_layout.addWidget(self.activity_sort_combo)

        self.cluster_list = QListWidget()
        self.cluster_list.setAlternatingRowColors(True)
        self.cluster_list.currentItemChanged.connect(self._on_cluster_item_current)
        self.cluster_list.itemClicked.connect(lambda: self.photo_tabs.setCurrentWidget(self.photo_grid))
        self.cluster_list.itemChanged.connect(self._on_cluster_item_changed)
        left_layout.addWidget(self.cluster_list, stretch=1)

        # Activity Default Caption box
        cap_box_frame = QFrame()
        cap_box_frame.setObjectName("panelFrame")
        cap_box_layout = QVBoxLayout(cap_box_frame)
        cap_box_layout.setContentsMargins(8, 8, 8, 8)
        cap_box_layout.setSpacing(4)
        lbl_cluster_cap = QLabel("Activity Default Caption")
        lbl_cluster_cap.setStyleSheet("font-size: 12px; font-weight: 600; color: #334155;")
        cap_box_layout.addWidget(lbl_cluster_cap)

        self.cluster_caption_edit = QLineEdit()
        self.cluster_caption_edit.setPlaceholderText("Default caption for photos in this activity...")
        self.cluster_caption_edit.textEdited.connect(self._on_cluster_caption_edited)
        self.cluster_caption_edit.setEnabled(False)
        cap_box_layout.addWidget(self.cluster_caption_edit)

        left_layout.addWidget(cap_box_frame)
        splitter.addWidget(left_pane)

        # Center Pane: Activity browser and collage selection review
        self.photo_tabs = QTabWidget()
        thumbnails = ThumbnailStore(self)
        self.photo_grid = PhotoGridWidget(thumbnails)
        self.review_grid = PhotoGridWidget(thumbnails, review=True)
        for grid in (self.photo_grid, self.review_grid):
            grid.photo_selection_changed.connect(self._set_photo_selected)
            grid.photo_focused.connect(self._on_photo_focused)
        self.photo_grid.auto_select_cluster_requested.connect(self._auto_pick_active_cluster)
        self.photo_grid.clear_cluster_requested.connect(self._clear_active_cluster)
        self.photo_tabs.addTab(self.photo_grid, "Browse Photos")
        self.photo_tabs.addTab(self.review_grid, "Selected Photos (0)")
        splitter.addWidget(self.photo_tabs)

        # Right Pane: Inspector & Live Caption Preview
        right_pane = QFrame()
        right_pane.setObjectName("panelFrame")
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)

        lbl_inspector = QLabel("Photo Preview & Caption Overlay")
        lbl_inspector.setStyleSheet("font-size: 13px; font-weight: 600; color: #1e293b;")
        right_layout.addWidget(lbl_inspector)

        self.caption_preview = CaptionPreviewWidget()
        right_layout.addWidget(self.caption_preview, stretch=1)

        self.placement_info_lbl = QLabel("")
        self.placement_info_lbl.setStyleSheet("font-size: 11px; color: #475569;")
        self.placement_info_lbl.setWordWrap(True)
        right_layout.addWidget(self.placement_info_lbl)

        self.photo_meta_lbl = QLabel("No photo being previewed.")
        self.photo_meta_lbl.setStyleSheet("font-size: 11px; color: #475569;")
        self.photo_meta_lbl.setWordWrap(True)
        right_layout.addWidget(self.photo_meta_lbl)

        self.chk_photo_selected = QCheckBox("Include this photo in collage")
        self.chk_photo_selected.setEnabled(False)
        self.chk_photo_selected.toggled.connect(self._on_inspector_select_toggled)
        right_layout.addWidget(self.chk_photo_selected)

        lbl_photo_cap = QLabel("Per-Photo Caption (AI suggestion or activity default):")
        lbl_photo_cap.setStyleSheet("font-size: 12px; font-weight: 600; color: #334155;")
        right_layout.addWidget(lbl_photo_cap)

        self.photo_caption_edit = QPlainTextEdit()
        self.photo_caption_edit.setMaximumHeight(68)
        self.photo_caption_edit.setPlaceholderText("Caption overlaid on this photo...")
        self.photo_caption_edit.setEnabled(False)
        self.photo_caption_edit.textChanged.connect(self._on_photo_caption_changed)
        right_layout.addWidget(self.photo_caption_edit)

        cap_btns = QHBoxLayout()
        self.btn_ai_caption = QPushButton("Use AI Caption")
        self.btn_ai_caption.setEnabled(False)
        self.btn_ai_caption.clicked.connect(self._use_ai_photo_caption)
        cap_btns.addWidget(self.btn_ai_caption)

        self.btn_reset_caption = QPushButton("Activity Default")
        self.btn_reset_caption.setEnabled(False)
        self.btn_reset_caption.clicked.connect(self._reset_photo_caption)
        cap_btns.addWidget(self.btn_reset_caption)

        self.btn_clear_caption = QPushButton("No Caption")
        self.btn_clear_caption.setEnabled(False)
        self.btn_clear_caption.clicked.connect(self._clear_photo_caption)
        cap_btns.addWidget(self.btn_clear_caption)
        right_layout.addLayout(cap_btns)

        splitter.addWidget(right_pane)
        splitter.setSizes([310, 680, 360])

        # --- Status Bar ---
        self.btn_cancel_ai = QPushButton("Cancel AI")
        self.btn_cancel_ai.setVisible(False)
        self.btn_cancel_ai.clicked.connect(self._cancel_ai_analysis)
        self.statusBar().addPermanentWidget(self.btn_cancel_ai)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.statusBar().showMessage("Click 'Add Folder...' to load photos.")

    def _apply_styles(self) -> None:
        self.setFont(QFont(ui_font_family(), 9))
        self.setStyleSheet(
            """
            QMainWindow, QDialog { background-color: #f4f6f9; color: #1e293b; }
            QLabel, QCheckBox { color: #1e293b; }
            QCheckBox:disabled { color: #94a3b8; }
            QFrame#toolbarFrame, QFrame#panelFrame {
                background-color: #ffffff;
                border: 1px solid #dce3ec;
                border-radius: 6px;
            }
            QPushButton {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                padding: 5px 11px;
                color: #1e293b;
            }
            QPushButton:hover { background-color: #f1f5f9; border-color: #94a3b8; }
            QPushButton:disabled { color: #94a3b8; background-color: #f8fafc; }
            QPushButton#primaryButton {
                background-color: #2563eb;
                border: 1px solid #1d4ed8;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 14px;
            }
            QPushButton#primaryButton:hover { background-color: #1d4ed8; }
            QPushButton#primaryButton:disabled { background-color: #93c5fd; border-color: #93c5fd; }
            QListWidget {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #dce3ec;
                border-radius: 6px;
                padding: 3px;
            }
            QListWidget::item { padding: 6px 6px; border-radius: 4px; color: #1e293b; }
            QListWidget::item:selected { background-color: #dbeafe; color: #1e3a8a; }
            QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 3px 6px;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
            }
            QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
                background-color: #f8fafc;
                color: #94a3b8;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #1e293b;
                selection-background-color: #dbeafe;
                selection-color: #1e3a8a;
            }
            """
        )

    # --- Folder Scanning & Clustering ---

    def _update_folders_button(self) -> None:
        count = len(self._folders)
        self.btn_folders.setText(f"Folders ({count})...")
        if self._folders:
            self.btn_folders.setToolTip("\n".join(str(p) for p in self._folders))
        else:
            self.btn_folders.setToolTip("View, add, or remove source photo folders")

    @staticmethod
    def _is_under_any_folder(path: Path, folders: list[Path]) -> bool:
        for folder in folders:
            try:
                path.relative_to(folder)
                return True
            except ValueError:
                continue
        return False

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add Photo Folder")
        if not folder:
            return
        resolved = Path(folder).resolve()
        if resolved in self._folders:
            self.statusBar().showMessage(f"Folder already added: {resolved}")
            return
        self._folders.append(resolved)
        self._update_folders_button()
        # Incrementally scan ONLY the newly added folder, skipping already-loaded photos
        existing_paths = {p.path for p in self._all_photos}
        self._start_scan([resolved], exclude_paths=existing_paths, merge_existing=True)

    def _manage_folders(self) -> None:
        dlg = PhotoFoldersDialog(self._folders, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_folders = dlg.get_folders()
        if new_folders == self._folders:
            return
        old_set = set(self._folders)
        added_folders = [f for f in new_folders if f not in old_set]
        self._folders = new_folders
        self._update_folders_button()

        if not self._folders:
            self._all_photos = []
            self._clusters = []
            with QSignalBlocker(self.year_combo):
                self.year_combo.clear()
            self._populate_cluster_list()
            self._show_cluster(None)
            self.btn_auto_all.setEnabled(False)
            self.btn_ai.setEnabled(False)
            self._update_total_selected_ui()
            self.statusBar().showMessage("Cleared photo folders. Click 'Add Folder...' to add photos.")
            return

        # Keep existing photos that still belong to at least one remaining folder (no rescan!)
        self._all_photos = [
            p for p in self._all_photos if self._is_under_any_folder(p.path, self._folders)
        ]

        if added_folders:
            existing_paths = {p.path for p in self._all_photos}
            self._start_scan(added_folders, exclude_paths=existing_paths, merge_existing=True)
        else:
            # Only removed folders — refresh years & clusters directly in memory
            self._refresh_years_and_recluster(preserve_year=True)
            self.statusBar().showMessage(
                f"Updated folders ({len(self._all_photos)} photos remaining across {len(self._folders)} folder(s))."
            )

    def _start_scan(
        self,
        folders: list[Path],
        exclude_paths: Optional[set[Path]] = None,
        merge_existing: bool = False,
    ) -> None:
        self.btn_open.setEnabled(False)
        self.btn_folders.setEnabled(False)
        self.btn_ai.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.btn_auto_all.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        label = str(folders[0]) if len(folders) == 1 else f"{len(folders)} folders"
        self.statusBar().showMessage(f"Scanning new photos in {label}...")

        self._scan_worker = ScanWorker(
            list(folders),
            recursive=True,
            exclude_paths=exclude_paths,
            merge_existing=merge_existing,
        )
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.finished_scan.connect(self._on_scan_finished)
        self._scan_worker.failed.connect(self._on_worker_failed)
        self._scan_worker.finished.connect(self._update_project_actions)
        self._scan_worker.start()
        self._update_project_actions()

    def _on_scan_progress(self, cur: int, total: int, name: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)
        self.statusBar().showMessage(f"Scanning {cur}/{total}: {name}")

    def _refresh_years_and_recluster(self, preserve_year: bool = False) -> None:
        prev_year = self.year_combo.currentData() if (preserve_year and self.year_combo.count() > 0) else None
        had_prev = preserve_year and self.year_combo.count() > 0

        years, _ = detect_available_years(self._all_photos)
        if had_prev and (prev_year is None or prev_year in years):
            target_year = prev_year
        else:
            target_year = None
        self._set_year_options(years, target_year)
        if not had_prev or target_year != prev_year:
            self.title_edit.setText("Year in Review" if target_year is None else f"{target_year} Year in Review")
        self._recluster_current_year()

    def _set_year_options(self, years: list[int], target_year: Optional[int]) -> None:
        with QSignalBlocker(self.year_combo):
            self.year_combo.clear()
            for year in years:
                self.year_combo.addItem(str(year), year)
            self.year_combo.addItem("All Years", None)
            index = self.year_combo.findData(target_year)
            self.year_combo.setCurrentIndex(index if index >= 0 else self.year_combo.count() - 1)

    def _on_scan_finished(self, photos: list[PhotoItem], merge_existing: bool = False) -> None:
        self.btn_open.setEnabled(True)
        self.btn_folders.setEnabled(True)
        self.progress_bar.setVisible(False)

        had_existing = merge_existing and bool(self._all_photos)
        if merge_existing:
            existing_ids = {p.id for p in self._all_photos}
            added = [p for p in photos if p.id not in existing_ids]
            self._all_photos.extend(added)
            self._all_photos.sort(key=lambda p: p.taken_at)
            added_count = len(added)
        else:
            self._all_photos = photos
            added_count = len(photos)

        if not self._all_photos:
            self.statusBar().showMessage("No supported photos found in the selected folder(s).")
            QMessageBox.information(
                self,
                "No Photos Found",
                "No supported image files (JPG, PNG, HEIC, WebP) were found in the selected folder(s).",
            )
            return

        self._refresh_years_and_recluster(preserve_year=had_existing)
        if had_existing:
            self.statusBar().showMessage(
                f"Added {added_count} new photo(s) ({len(self._all_photos)} total across "
                f"{len(self._folders)} folder(s)). {len(self._clusters)} activity clusters."
            )
        else:
            self.statusBar().showMessage(
                f"Loaded {len(self._all_photos)} photos. Identified {len(self._clusters)} activity clusters."
            )

    def _recluster_current_year(self) -> None:
        year = self.year_combo.currentData()
        filtered = filter_photos_by_year(self._all_photos, year)
        self._clusters = cluster_activities(filtered, self._cluster_settings)
        compute_uniform_quotas(self._clusters, self.target_spin.value())
        self._reset_activity_view()

    def _reset_activity_view(self) -> None:
        self._active_cluster = None
        self._populate_cluster_list()
        with QSignalBlocker(self.cluster_list):
            self.cluster_list.setCurrentRow(0)
        self._show_cluster(self._cluster_for_item(self.cluster_list.currentItem()))
        self.btn_auto_all.setEnabled(bool(self._clusters))
        self.btn_ai.setEnabled(bool(self._clusters))
        self._update_total_selected_ui()

    def _populate_cluster_list(self) -> None:
        self._clusters_by_id = {c.cluster_id: c for c in self._clusters}
        mode = self.activity_sort_combo.currentData()
        if mode in ("date_old", "date_new"):
            displayed = sorted(
                self._clusters, key=lambda c: (c.start_date, c.cluster_id), reverse=mode == "date_new"
            )
        else:
            # The miscellaneous bucket has no activity rank.
            displayed = sorted(
                self._clusters,
                key=lambda c: (c.is_other_bucket, c.score if mode == "rank_low" else -c.score, c.start_date),
            )
        if list(self._cluster_items) != [c.cluster_id for c in displayed]:
            with QSignalBlocker(self.cluster_list):
                self.cluster_list.clear()
                self._cluster_items.clear()
                for cluster in displayed:
                    item = QListWidgetItem()
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setData(Qt.ItemDataRole.UserRole, cluster.cluster_id)
                    item.setToolTip(
                        "The checkbox controls suggested picks. A ✓ marks an activity with photos in the collage."
                    )
                    self.cluster_list.addItem(item)
                    self._cluster_items[cluster.cluster_id] = item
                if self._active_cluster is not None:
                    item = self._cluster_items.get(self._active_cluster.cluster_id)
                    if item is not None:
                        self.cluster_list.setCurrentItem(item)
        self._refresh_cluster_list_labels()

    def _cluster_for_item(self, item: Optional[QListWidgetItem]) -> Optional[ActivityCluster]:
        return self._clusters_by_id.get(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _format_cluster_item_text(self, c: ActivityCluster, selected_count: int) -> str:
        prefix = ("✓ " if selected_count else "") + ("[Other] " if c.is_other_bucket else "")
        ai_tag = f"  |  AI: {int(round(c.ai_importance))}" if c.ai_importance is not None else ""
        return (
            f"{prefix}{c.default_caption or c.auto_label}\n"
            f"   {c.date_range_str}  |  Pick {selected_count}/{c.suggested_count}  ({len(c.photos)} photos){ai_tag}"
        )

    def _refresh_cluster_list_labels(self) -> None:
        with QSignalBlocker(self.cluster_list):
            for cluster_id, item in self._cluster_items.items():
                cluster = self._clusters_by_id[cluster_id]
                selected_count = cluster.selected_count
                item.setText(self._format_cluster_item_text(cluster, selected_count))
                item.setCheckState(Qt.CheckState.Checked if cluster.included else Qt.CheckState.Unchecked)
                item.setBackground(QBrush(QColor("#dcfce7")) if selected_count else QBrush())

    # --- Event Handlers ---

    def _on_year_changed(self) -> None:
        if self._updating_ui or not self._all_photos:
            return
        yr = self.year_combo.currentData()
        if yr is not None:
            self.title_edit.setText(f"{yr} Year in Review")
        else:
            self.title_edit.setText("Year in Review")
        self._recluster_current_year()

    def _on_target_photos_changed(self, value: int) -> None:
        self._collage_config.target_total_photos = value
        if self._clusters:
            compute_uniform_quotas(self._clusters, value)
            self._refresh_cluster_list_labels()
        self._update_total_selected_ui()

    def _on_orientation_changed(self) -> None:
        self._collage_config.orientation = str(self.orient_combo.currentData() or "portrait")
        self._update_project_actions()

    def _on_title_changed(self) -> None:
        self._collage_config.include_title = self.chk_title.isChecked()
        self._collage_config.title = self.title_edit.text()
        self.title_edit.setEnabled(self._collage_config.include_title)
        self._update_project_actions()

    def _open_cluster_settings(self) -> None:
        dlg = ClusterSettingsDialog(self._cluster_settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._cluster_settings = dlg.get_settings()
            if self._all_photos:
                self._recluster_current_year()

    # --- Remote Ollama AI Analysis & Fast Prefilter ---

    def _load_ollama_settings(self) -> OllamaSettings:
        qs = QSettings("YearInReviewCollage", "CollageApp")
        return OllamaSettings(
            host_url=str(qs.value("ollama/host_url", "http://localhost:11434")),
            model=str(qs.value("ollama/model", "")),
            max_photos_per_cluster=int(qs.value("ollama/max_photos_per_cluster", 0)),
            enable_local_prefilter=str(qs.value("ollama/enable_local_prefilter", "true")).lower() == "true",
        )

    def _save_ollama_settings(self, s: OllamaSettings) -> None:
        qs = QSettings("YearInReviewCollage", "CollageApp")
        qs.setValue("ollama/host_url", s.host_url)
        qs.setValue("ollama/model", s.model)
        qs.setValue("ollama/max_photos_per_cluster", s.max_photos_per_cluster)
        qs.setValue("ollama/enable_local_prefilter", "true" if s.enable_local_prefilter else "false")

    def _open_ollama_dialog(self) -> None:
        dlg = OllamaDialog(self._ollama_settings, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._ollama_settings = dlg.get_settings()
        self._save_ollama_settings(self._ollama_settings)
        if dlg.run_requested and self._clusters:
            self._start_ai_analysis()

    def _start_ai_analysis(self) -> None:
        if self._background_work_running():
            return
        if not self._ollama_settings.model.strip():
            self.statusBar().showMessage("Choose a vision model in AI Analyze settings, then retry.")
            return
        if not any(c.photos and not c.is_other_bucket for c in self._clusters):
            self.statusBar().showMessage("No activities to analyze. Ollama does not rank the Other Moments bucket.")
            return
        self._set_ai_running(True)
        self.statusBar().showMessage(
            f"Running prefilter + Ollama ({self._ollama_settings.model}) at {self._ollama_settings.host_url}..."
        )

        self._ollama_worker = OllamaWorker(self._clusters, self._ollama_settings)
        self._ollama_worker.progress.connect(self._on_ai_progress)
        self._ollama_worker.photo_scored.connect(self._on_ai_photo_scored)
        self._ollama_worker.cluster_updated.connect(self._on_ai_cluster_updated)
        self._ollama_worker.finished_ai.connect(self._on_ai_finished)
        self._ollama_worker.failed.connect(self._on_ai_failed)
        self._ollama_worker.finished.connect(self._update_project_actions)
        self._ollama_worker.start()
        self._update_project_actions()

    def _set_ai_running(self, running: bool) -> None:
        self._ai_work_running = running
        self.btn_cancel_ai.setVisible(running)
        self.btn_cancel_ai.setEnabled(running)
        self.progress_bar.setVisible(running)
        if running:
            self.progress_bar.setRange(0, 0)
        self.btn_open.setEnabled(not running)
        self.btn_folders.setEnabled(not running)
        self.btn_ai.setEnabled(not running and bool(self._clusters))
        self.btn_auto_all.setEnabled(not running and bool(self._clusters))
        # Reclustering replaces the activities that the worker is updating.
        self.year_combo.setEnabled(not running)
        self.btn_settings.setEnabled(not running)
        self._update_project_actions()

    def _on_ai_photo_scored(self, cluster: ActivityCluster, photo: PhotoItem) -> None:
        self.review_grid.update_photo_live(photo)
        if self._active_cluster is cluster:
            self.photo_grid.update_photo_live(photo)
            if self._focused_photo is photo:
                self._update_inspector(photo, preserve_caption_edit=True)

    def _on_ai_cluster_updated(self, cluster: ActivityCluster) -> None:
        # Keep the model ranked, independently of the sidebar's display order.
        real_clusters = [c for c in self._clusters if not c.is_other_bucket]
        other_clusters = [c for c in self._clusters if c.is_other_bucket]
        real_clusters.sort(key=lambda c: (-c.score, c.start_date))
        self._clusters = real_clusters + other_clusters

        self._populate_cluster_list()

        if self._active_cluster is cluster:
            self._refresh_ai_preview(cluster)

    def _refresh_ai_preview(self, cluster: ActivityCluster) -> None:
        if self.cluster_caption_edit.text() != cluster.default_caption:
            self.cluster_caption_edit.setText(cluster.default_caption)
        self.photo_grid.refresh_header()
        if self._focused_photo is not None:
            self._update_inspector(self._focused_photo, preserve_caption_edit=True)

    def _cancel_ai_analysis(self) -> None:
        if self._refinement_key is not None and self._refinement_worker is not None:
            self._refinement_worker.request_cancel()
            self.btn_cancel_ai.setEnabled(False)
            self.statusBar().showMessage("Stopping layout refinement after the current step...")
        elif self._ollama_worker is not None and self._ai_work_running:
            self._ollama_worker.request_cancel()
            self.btn_cancel_ai.setEnabled(False)
            self.statusBar().showMessage("Cancelling AI analysis after current image...")

    def _on_ai_progress(self, cur: int, total: int, message: str) -> None:
        if not self.btn_cancel_ai.isEnabled():
            return
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(cur)
        else:
            self.progress_bar.setRange(0, 0)
        self.statusBar().showMessage(f"AI: {message}")

    def _on_ai_finished(self, ranked_clusters: list[ActivityCluster], was_cancelled: bool) -> None:
        self._clusters = ranked_clusters
        self._set_ai_running(False)

        # Re-apply top-N included defaults and recompute uniform quotas based on new AI ranking
        for idx, c in enumerate(self._clusters, start=1):
            if not c.is_other_bucket:
                c.included = idx <= self._cluster_settings.max_top_activities
        compute_uniform_quotas(self._clusters, self.target_spin.value())

        self._populate_cluster_list()
        current_cluster = self._cluster_for_item(self.cluster_list.currentItem())
        if current_cluster is not None and current_cluster is self._active_cluster:
            self.photo_grid.set_cluster(current_cluster)
            self._refresh_ai_preview(current_cluster)
        else:
            with QSignalBlocker(self.cluster_list):
                self.cluster_list.setCurrentRow(0)
            self._show_cluster(self._cluster_for_item(self.cluster_list.currentItem()))
        self._update_total_selected_ui()

        if was_cancelled:
            self.statusBar().showMessage("AI analysis cancelled (partial scores kept).")
        else:
            self.statusBar().showMessage(
                "AI analysis complete: activity rankings and photo captions updated. "
                "Click 'Auto-Pick Suggested' to select top-scoring photos."
            )

    def _on_ai_failed(self, error_msg: str) -> None:
        self._set_ai_running(False)
        self._on_worker_failed(error_msg)
        self.statusBar().showMessage("AI analysis failed. Check the Ollama host and model settings, then retry.")

    def _start_layout_refinement(self) -> None:
        if self._background_work_running():
            return
        if not self._ollama_settings.model.strip():
            self.statusBar().showMessage("Choose a vision model in AI Analyze settings, then retry.")
            return
        selected = self._gather_selected_items()
        if len(selected) < 2:
            return
        config = self._current_collage_config()
        self._refinement_key = self._layout_key(selected, config)
        self._refinement_worker = LayoutRefinementWorker(
            selected, config, self._ollama_settings, self._subject_sizes,
        )
        self._refinement_worker.progress.connect(self._on_ai_progress)
        self._refinement_worker.completed.connect(self._on_layout_refined)
        self._refinement_worker.failed.connect(self._on_layout_refinement_failed)
        self._refinement_worker.finished.connect(self._update_project_actions)
        self._set_ai_running(True)
        self.statusBar().showMessage(f"Measuring main subjects with {self._ollama_settings.model}…")
        self._refinement_worker.start()

    def _on_layout_refined(self, result: RefinementResult) -> None:
        key, self._refinement_key = self._refinement_key, None
        self._set_ai_running(False)
        selected = self._gather_selected_items()
        config = self._current_collage_config()
        if key != self._layout_key(selected, config):
            self.statusBar().showMessage("Layout refinement results were not applied because the collage changed.")
            return
        if result.layout is None:
            self.statusBar().showMessage("Layout refinement cancelled. Kept the current layout.")
            return
        self._scored_layout = result.layout
        self._scored_layout_key = key
        self._update_project_actions()
        self.statusBar().showMessage(
            f"Ready to export. Balanced {result.estimated} photos; average estimated subject-size difference "
            f"from the median: {result.before:.2f} → {result.after:.2f} in."
        )

    def _on_layout_refinement_failed(self, error_msg: str) -> None:
        self._refinement_key = None
        self._set_ai_running(False)
        self.statusBar().showMessage("Layout refinement failed; the current layout was not changed.")
        QMessageBox.warning(self, "Could Not Refine Layout", error_msg)

    def _on_cluster_item_current(
        self, current: Optional[QListWidgetItem], _previous: Optional[QListWidgetItem]
    ) -> None:
        self.photo_tabs.setCurrentWidget(self.photo_grid)
        self._show_cluster(self._cluster_for_item(current))

    def _show_cluster(self, cluster: Optional[ActivityCluster], photo: Optional[PhotoItem] = None) -> None:
        self._active_cluster = cluster
        self.cluster_caption_edit.setEnabled(cluster is not None)
        self.cluster_caption_edit.setText(cluster.default_caption if cluster is not None else "")
        self.photo_grid.set_cluster(cluster)
        if photo is None and cluster is not None and cluster.photos:
            photo = cluster.photos[0]
        self._show_photo(photo)

    def _on_cluster_item_changed(self, item: QListWidgetItem) -> None:
        if self._updating_ui:
            return
        cluster = self._cluster_for_item(item)
        if cluster is not None:
            cluster.included = item.checkState() == Qt.CheckState.Checked
            compute_uniform_quotas(self._clusters, self.target_spin.value())
            self._refresh_cluster_list_labels()
            self._update_total_selected_ui()

    def _on_cluster_caption_edited(self, text: str) -> None:
        if self._updating_ui or self._active_cluster is None:
            return
        self._active_cluster.default_caption = text
        self._refresh_cluster_list_labels()
        self.photo_grid.refresh_header()
        if self._focused_photo is not None and self._focused_photo.custom_caption is None:
            self._update_inspector(self._focused_photo)

    def _on_photo_focused(self, photo: PhotoItem, cluster: ActivityCluster) -> None:
        if cluster is not self._active_cluster:
            with QSignalBlocker(self.cluster_list):
                self.cluster_list.setCurrentItem(self._cluster_items[cluster.cluster_id])
            self._show_cluster(cluster, photo)
        else:
            self._show_photo(photo)

    def _show_photo(self, photo: Optional[PhotoItem]) -> None:
        self._focused_photo = photo
        for grid in (self.photo_grid, self.review_grid):
            grid.set_focused_photo(photo.id if photo is not None else None)
        self._update_inspector(photo)

    def _on_inspector_select_toggled(self, checked: bool) -> None:
        if not self._updating_ui and self._focused_photo is not None:
            self._set_photo_selected(self._focused_photo, checked)

    def _set_photo_selected(self, photo: PhotoItem, selected: bool) -> None:
        photo.selected = selected
        self._refresh_selection_ui(photo.id)

    def _refresh_selection_ui(self, photo_id: Optional[str] = None) -> None:
        self.photo_grid.refresh_selection(photo_id)
        self._refresh_cluster_list_labels()
        self._update_total_selected_ui()
        if self._focused_photo is not None:
            with QSignalBlocker(self.chk_photo_selected):
                self.chk_photo_selected.setChecked(self._focused_photo.selected)

    def _on_photo_caption_changed(self) -> None:
        if self._updating_ui or self._focused_photo is None or self._active_cluster is None:
            return
        new_text = self.photo_caption_edit.toPlainText().replace("\n", " ")
        auto_default = self._focused_photo.ai_caption or self._active_cluster.default_caption
        if new_text == auto_default:
            self._focused_photo.custom_caption = None
        else:
            self._focused_photo.custom_caption = new_text
        self.caption_preview.update_caption(
            self._focused_photo.effective_caption(self._active_cluster.default_caption)
        )
        self._refresh_placement_info()

    def _use_ai_photo_caption(self) -> None:
        if self._focused_photo is None or not self._focused_photo.ai_caption:
            return
        self._focused_photo.custom_caption = None
        self._update_inspector(self._focused_photo)

    def _reset_photo_caption(self) -> None:
        if self._focused_photo is None or self._active_cluster is None:
            return
        if self._focused_photo.ai_caption:
            self._focused_photo.custom_caption = self._active_cluster.default_caption
        else:
            self._focused_photo.custom_caption = None
        self._update_inspector(self._focused_photo)

    def _clear_photo_caption(self) -> None:
        if self._focused_photo is None:
            return
        self._focused_photo.custom_caption = ""
        self._update_inspector(self._focused_photo)

    def _auto_pick_all(self) -> None:
        if not self._clusters:
            return
        count = auto_select_suggested_photos(self._clusters)
        self._refresh_selection_ui()
        self.statusBar().showMessage(f"Auto-selected {count} evenly distributed photos across included activities.")

    def _auto_pick_active_cluster(self) -> None:
        if self._active_cluster is None:
            return
        auto_select_suggested_photos([self._active_cluster])
        self._refresh_selection_ui()

    def _clear_active_cluster(self) -> None:
        if self._active_cluster is None:
            return
        for p in self._active_cluster.photos:
            p.selected = False
        self._refresh_selection_ui()

    def _update_inspector(self, photo: Optional[PhotoItem], *, preserve_caption_edit: bool = False) -> None:
        self._updating_ui = True
        if photo is None or self._active_cluster is None:
            self.caption_preview.set_photo_and_caption(None, "")
            self.photo_meta_lbl.setText("No photo being previewed.")
            self.placement_info_lbl.setText("")
            self.chk_photo_selected.setEnabled(False)
            self.chk_photo_selected.setChecked(False)
            self.photo_caption_edit.setEnabled(False)
            self.photo_caption_edit.setPlainText("")
            self.btn_ai_caption.setEnabled(False)
            self.btn_reset_caption.setEnabled(False)
            self.btn_clear_caption.setEnabled(False)
            self._updating_ui = False
            return

        effective = photo.effective_caption(self._active_cluster.default_caption)
        self.caption_preview.set_photo_and_caption(photo.path, effective)

        gps_str = f"{photo.lat:.4f}, {photo.lon:.4f}" if photo.has_gps else "No GPS"
        meta_lines = [
            f"File: {photo.path.name}  ({photo.width}x{photo.height})",
            f"Taken: {photo.taken_at.strftime('%Y-%m-%d %I:%M %p')} ({photo.date_source})  |  GPS: {gps_str}",
        ]
        if photo.ai_score is not None:
            reason_suffix = f" - {photo.ai_reason}" if photo.ai_reason else ""
            meta_lines.append(f"AI Family Engagement: {int(round(photo.ai_score))}/100{reason_suffix}")
        self.photo_meta_lbl.setText("\n".join(meta_lines))
        self.chk_photo_selected.setEnabled(True)
        self.chk_photo_selected.setChecked(photo.selected)

        self.photo_caption_edit.setEnabled(True)
        editing_custom_caption = (
            preserve_caption_edit and self.photo_caption_edit.hasFocus() and photo.custom_caption is not None
        )
        if not editing_custom_caption and self.photo_caption_edit.toPlainText() != effective:
            self.photo_caption_edit.setPlainText(effective)
        self.btn_ai_caption.setEnabled(bool(photo.ai_caption))
        self.btn_reset_caption.setEnabled(True)
        self.btn_clear_caption.setEnabled(True)
        self._refresh_placement_info()
        self._updating_ui = False

    def _refresh_placement_info(self) -> None:
        box = self.caption_preview.caption_box
        if box is None:
            self.placement_info_lbl.setText("Caption overlay disabled (blank caption).")
        else:
            theme = "dark text on light pill" if box.mean_luminance >= 0.62 else "white text on dark pill"
            self.placement_info_lbl.setText(
                f"Background-aware placement: clutter={box.clutter_score:.2f}, {theme}"
            )

    def _selected_photo_entries(self) -> list[tuple[PhotoItem, ActivityCluster]]:
        return [(photo, cluster) for cluster in self._clusters for photo in cluster.selected_photos]

    def _gather_selected_items(self) -> list[tuple[PhotoItem, str]]:
        return [
            (photo, photo.effective_caption(cluster.default_caption))
            for photo, cluster in self._selected_photo_entries()
        ]

    def _update_total_selected_ui(self) -> None:
        entries = self._selected_photo_entries()
        total_sel = len(entries)
        target = self.target_spin.value()
        self.review_grid.set_selected_photos(entries, target)
        self.photo_tabs.setTabText(self.photo_tabs.indexOf(self.review_grid), f"Selected Photos ({total_sel})")
        self.total_selected_lbl.setText(f"Total: {total_sel} / {target}")
        self.toolbar_selected_badge.setText(f"Total Selected: {total_sel} / {target}")
        if total_sel == target and total_sel > 0:
            bg, fg, border = "#dcfce7", "#166534", "#86efac"
        elif total_sel > target:
            bg, fg, border = "#fef3c7", "#92400e", "#fcd34d"
        else:
            bg, fg, border = "#eff6ff", "#1d4ed8", "#bfdbfe"
        self.toolbar_selected_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 10px; font-weight: 600; font-size: 12px; padding: 4px 10px;"
        )
        self.photo_grid.set_total_selected(total_sel, target)
        self._update_project_actions()

    # --- Project Save and Restore ---

    def _background_work_running(self) -> bool:
        return self._ai_work_running or any(
            worker is not None and worker.isRunning()
            for worker in (self._scan_worker, self._ollama_worker, self._export_worker, self._refinement_worker)
        )

    def _update_project_actions(self) -> None:
        idle = not self._background_work_running()
        count = sum(cluster.selected_count for cluster in self._clusters)
        self.btn_save_project.setEnabled(idle)
        self.btn_restore_project.setEnabled(idle)
        self.btn_refine_layout.setEnabled(idle and count >= 2)
        self.btn_export.setEnabled(idle and count > 0)
        if self._scored_layout is not None:
            key = self._layout_key(self._gather_selected_items(), self._current_collage_config())
            if self._scored_layout_key == key:
                self.btn_export.setText("Export AI Layout…")
                self.btn_export.setToolTip("Export the exact subject-balanced layout generated by AI Refine Layout")
                return
            self.btn_export.setToolTip("The picks or page geometry changed. Run AI Refine Layout again to update it.")
        else:
            self.btn_export.setToolTip("Export the two-page collage as an editable PowerPoint file")
        self.btn_export.setText("Export PPTX...")

    def _current_collage_config(self) -> CollageConfig:
        return replace(
            self._collage_config,
            target_total_photos=self.target_spin.value(),
            title=self.title_edit.text(),
            include_title=self.chk_title.isChecked(),
            orientation=self.orient_combo.currentData() or "portrait",
            crop_to_fill=False,
        )

    @staticmethod
    def _layout_key(selected: list[tuple[PhotoItem, str]], config: CollageConfig) -> tuple:
        return (
            config.orientation, config.margin_in, config.gutter_in,
            config.title_height_in if config.has_title else None,
            frozenset((photo.path, photo.width, photo.height) for photo, _ in selected),
        )

    def _reusable_layout(
        self, selected: list[tuple[PhotoItem, str]], config: CollageConfig
    ) -> Optional[list[PlacedPhoto]]:
        key = self._layout_key(selected, config)
        if self._scored_layout_key == key:
            layout = self._scored_layout
        elif self._restored_layout_key == key:
            layout = self._restored_layout
        else:
            return None
        if layout is None:
            return None
        by_path = {photo.path: (photo, caption) for photo, caption in selected}
        result = []
        for placement in layout:
            photo, caption = by_path[placement.photo.path]
            result.append(replace(placement, photo=photo, caption=caption, caption_box=None))
        return result

    def _collage_layout(self, selected: list[tuple[PhotoItem, str]], config: CollageConfig) -> list[PlacedPhoto]:
        existing = self._reusable_layout(selected, config)
        if existing is not None:
            return existing
        return compute_two_page_layout(selected, config)

    def _remember_layout(
        self, layout: list[PlacedPhoto] | None, selected: list[tuple[PhotoItem, str]], config: CollageConfig,
    ) -> None:
        self._restored_layout = layout
        self._restored_layout_key = self._layout_key(selected, config) if layout is not None else None

    def _capture_project(self, *, plan_layout: bool = False) -> CollageProject:
        config = self._current_collage_config()
        selected = self._gather_selected_items()
        layout = self._collage_layout(selected, config) if plan_layout else self._reusable_layout(selected, config)
        return CollageProject(
            self._folders, self.year_combo.currentData(), self._all_photos, self._clusters,
            self._cluster_settings, config, layout or [],
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._background_work_running():
            self.statusBar().showMessage("Wait for the current operation to finish or cancel it before closing.")
            event.ignore()
            return
        if self._capture_project().to_payload() != self._saved_project_state:
            button = QMessageBox.StandardButton
            answer = QMessageBox.question(
                self, "Save Project Before Closing?", "Save your changes to the collage project before closing?",
                button.Save | button.Discard | button.Cancel, button.Save,
            )
            if answer != button.Discard and (answer != button.Save or not self._save_project()):
                event.ignore()
                return
        super().closeEvent(event)

    def _save_project(self) -> bool:
        if self._background_work_running():
            return False
        year = self.year_combo.currentData()
        name = f"year_in_review_{year}" if year is not None else "year_in_review"
        suggested_path = self._project_path or (default_save_dir() / f"{name}.collage.json")
        filename, _ = QFileDialog.getSaveFileName(self, "Save Collage Project", str(suggested_path), PROJECT_FILTER)
        if not filename:
            return False
        path = Path(filename)
        if path.suffix.lower() != ".json":
            path = path.with_name(path.name + ".collage.json")
            if path.exists() and QMessageBox.question(
                self, "Replace Project File?", f"{path.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return False

        try:
            project = self._capture_project(plan_layout=True)
            project.save(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Save Project", str(exc))
            return False
        self._project_path = path
        self._remember_layout(project.layout, self._gather_selected_items(), project.config)
        self._saved_project_state = project.to_payload()
        self.statusBar().showMessage(f"Saved project to {path}")
        return True

    def _restore_project(self) -> None:
        if self._background_work_running():
            return
        directory = self._project_path.parent if self._project_path is not None else default_save_dir()
        filename, _ = QFileDialog.getOpenFileName(self, "Restore Collage Project", str(directory), PROJECT_FILTER)
        if not filename:
            return
        path = Path(filename)
        try:
            project = CollageProject.load(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Restore Project", str(exc))
            return
        if self._all_photos and QMessageBox.question(
            self, "Replace Current Collage?", "Restoring this project will replace the current collage. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self._apply_project(project, path)

    def _apply_project(self, project: CollageProject, path: Path) -> None:
        self._project_path = path
        self._folders = project.folders
        self._all_photos = project.photos
        self._clusters = project.clusters
        self._cluster_settings = project.cluster_settings
        self._collage_config = config = project.config
        self._scored_layout = self._scored_layout_key = None
        selected = self._gather_selected_items()
        # Older projects saved rectangles meant to be filled by cropped images.
        # Keep valid uncropped layouts, and re-optimize the rest on save/export.
        compatible_layout = (
            len(project.layout) == len(selected)
            and all(math.isclose(p.width_in / p.height_in, p.photo.aspect_ratio, rel_tol=1e-5) for p in project.layout)
        )
        self._remember_layout(project.layout if compatible_layout else None, selected, config)

        self._update_folders_button()
        years, _ = detect_available_years(self._all_photos)
        self._set_year_options(years, project.year)
        with (
            QSignalBlocker(self.target_spin), QSignalBlocker(self.orient_combo),
            QSignalBlocker(self.chk_title), QSignalBlocker(self.title_edit),
        ):
            self.target_spin.setValue(config.target_total_photos)
            self.orient_combo.setCurrentIndex(self.orient_combo.findData(config.orientation))
            self.chk_title.setChecked(config.include_title)
            self.title_edit.setText(config.title)
            self.title_edit.setEnabled(config.include_title)
        self._reset_activity_view()
        self.photo_tabs.setCurrentWidget(self.review_grid)
        self._saved_project_state = self._capture_project().to_payload()
        self.statusBar().showMessage(f"Restored {path.name} ({len(self._selected_photo_entries())} selected photos).")

    # --- PPTX Export ---

    def _export_pptx(self) -> None:
        if self._background_work_running():
            return
        selected = self._gather_selected_items()
        if not selected:
            QMessageBox.warning(self, "No Photos Selected", "Select at least one photo before exporting.")
            return

        config = self._current_collage_config()
        layout = self._reusable_layout(selected, config)
        if self._scored_layout_key == self._layout_key(selected, config):
            layout_name = "the subject-balanced layout"
        else:
            layout_name = "the saved layout" if layout is not None else "a new layout"
            if self._scored_layout is not None:
                button = QMessageBox.StandardButton
                if QMessageBox.question(
                    self,
                    "AI Layout No Longer Matches",
                    "The selected photos or page geometry changed after AI refinement. "
                    "Export without that refinement? Choose Cancel to run AI Refine Layout again "
                    "or revert the changes.",
                    button.Yes | button.Cancel,
                    button.Cancel,
                ) != button.Yes:
                    return

        default_name = "year_in_review_collage.pptx"
        yr = self.year_combo.currentData()
        if yr is not None:
            default_name = f"year_in_review_{yr}.pptx"

        out_file, _ = QFileDialog.getSaveFileName(
            self,
            "Save Year-in-Review Collage (PPTX)",
            str(default_save_dir() / default_name),
            "PowerPoint Presentation (*.pptx)",
        )
        if not out_file:
            return
        if not out_file.lower().endswith(".pptx"):
            out_file += ".pptx"

        self.btn_export.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(selected))
        self.progress_bar.setValue(0)
        self.statusBar().showMessage(f"Exporting {layout_name}…")

        self._export_worker = ExportWorker(selected, Path(out_file), config, layout, layout_name=layout_name)
        self._export_worker.progress.connect(self._on_export_progress)
        self._export_worker.finished_export.connect(self._on_export_finished)
        self._export_worker.failed.connect(self._on_worker_failed)
        self._export_worker.finished.connect(self._update_project_actions)
        self._export_worker.start()
        self._update_project_actions()

    def _on_export_progress(self, cur: int, total: int, name: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)
        self.statusBar().showMessage(f"Placing photo {cur}/{total}: {name}")

    def _on_export_finished(self, path_str: str, count: int, layout_name: str) -> None:
        self.progress_bar.setVisible(False)
        self._update_total_selected_ui()
        self.statusBar().showMessage(f"Exported {count} photos using {layout_name} to {path_str}")

        reply = QMessageBox.question(
            self,
            "Collage Exported",
            f"Saved your 2-slide 8.5x11 collage ({count} photos) using {layout_name} to:\n{path_str}\n\nOpen it now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                os.startfile(path_str)  # type: ignore[attr-defined]
            except Exception as exc:
                QMessageBox.warning(self, "Could Not Open File", f"Saved successfully, but could not launch PowerPoint:\n{exc}")

    def _on_worker_failed(self, error_msg: str) -> None:
        self.progress_bar.setVisible(False)
        self.btn_cancel_ai.setVisible(False)
        self.btn_open.setEnabled(True)
        self.btn_folders.setEnabled(True)
        self.btn_ai.setEnabled(bool(self._clusters))
        self.btn_auto_all.setEnabled(bool(self._clusters))
        self._update_total_selected_ui()
        self.statusBar().showMessage("Operation failed.")
        QMessageBox.critical(self, "Error", error_msg)
