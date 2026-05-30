import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QGroupBox, QGridLayout, QFileDialog,
    QSplitter, QComboBox, QCheckBox, QSpinBox, QProgressBar, QTabWidget
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QDateTime
from PyQt5.QtGui import QImage, QPixmap
import yaml
from typing import Dict, Optional
import os

from src.defect_detection import DefectDetector, DefectVisualizer


class ImageProcessorThread(QThread):
    frame_processed = pyqtSignal(dict)
    
    def __init__(self, detector: DefectDetector, visualizer: DefectVisualizer):
        super().__init__()
        self.detector = detector
        self.visualizer = visualizer
        self.test_image = None
        self.test_depth = None
        self.running = False
    
    def set_test_image(self, image: np.ndarray, depth: Optional[np.ndarray] = None):
        self.test_image = image
        self.test_depth = depth
    
    def run(self):
        if self.test_image is None:
            return
        
        try:
            results = self.detector.detect_defects(self.test_image, self.test_depth)
            
            heatmap_overlay = self.visualizer.create_heatmap_overlay(
                self.test_image, results['diff_map']
            )
            bbox_image = self.visualizer.draw_bounding_boxes(
                heatmap_overlay, results['defect_regions']
            )
            
            statistics = self.detector.get_statistics(results)
            stats_chart = self.visualizer.create_statistics_chart(statistics)
            
            output = {
                'original': self.test_image,
                'heatmap': heatmap_overlay,
                'bbox': bbox_image,
                'mask': results['defect_mask'],
                'results': results,
                'statistics': statistics,
                'stats_chart': stats_chart
            }
            
            self.frame_processed.emit(output)
        except Exception as e:
            print(f"Error in processing: {e}")


class DefectDetectionUI(QMainWindow):
    def __init__(self, config_path: str = 'config/config.yaml'):
        super().__init__()
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.detector = DefectDetector(config_path)
        self.visualizer = DefectVisualizer()
        
        self.reference_image = None
        self.test_image = None
        
        self.processor_thread = ImageProcessorThread(self.detector, self.visualizer)
        self.processor_thread.frame_processed.connect(self.on_frame_processed)
        
        self.init_ui()
        
    def init_ui(self):
        ui_config = self.config['ui']
        self.setWindowTitle(ui_config['window_title'])
        self.setGeometry(100, 100, ui_config['window_width'], ui_config['window_height'])
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_panel = self.create_left_panel()
        right_panel = self.create_right_panel()
        
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([ui_config['window_width'] * 0.7, ui_config['window_width'] * 0.3])
        
        main_layout.addWidget(splitter)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_display)
        self.timer.start(ui_config['update_interval'])
    
    def create_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        self.tab_widget = QTabWidget()
        
        self.tab_widget.addTab(self.create_display_tab(), "检测视图")
        self.tab_widget.addTab(self.create_comparison_tab(), "对比视图")
        self.tab_widget.addTab(self.create_3d_tab(), "3D 重建")
        
        layout.addWidget(self.tab_widget)
        
        return panel
    
    def create_display_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        display_grid = QGridLayout()
        
        self.original_label = QLabel("原始图像")
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(320, 240)
        self.original_label.setStyleSheet("border: 2px solid gray;")
        
        self.heatmap_label = QLabel("缺陷热力图")
        self.heatmap_label.setAlignment(Qt.AlignCenter)
        self.heatmap_label.setMinimumSize(320, 240)
        self.heatmap_label.setStyleSheet("border: 2px solid gray;")
        
        self.mask_label = QLabel("缺陷掩码")
        self.mask_label.setAlignment(Qt.AlignCenter)
        self.mask_label.setMinimumSize(320, 240)
        self.mask_label.setStyleSheet("border: 2px solid gray;")
        
        self.bbox_label = QLabel("检测结果")
        self.bbox_label.setAlignment(Qt.AlignCenter)
        self.bbox_label.setMinimumSize(320, 240)
        self.bbox_label.setStyleSheet("border: 2px solid gray;")
        
        display_grid.addWidget(QLabel("原始图像"), 0, 0, alignment=Qt.AlignCenter)
        display_grid.addWidget(QLabel("缺陷热力图"), 0, 1, alignment=Qt.AlignCenter)
        display_grid.addWidget(self.original_label, 1, 0)
        display_grid.addWidget(self.heatmap_label, 1, 1)
        display_grid.addWidget(QLabel("缺陷掩码"), 2, 0, alignment=Qt.AlignCenter)
        display_grid.addWidget(QLabel("检测结果"), 2, 1, alignment=Qt.AlignCenter)
        display_grid.addWidget(self.mask_label, 3, 0)
        display_grid.addWidget(self.bbox_label, 3, 1)
        
        layout.addLayout(display_grid)
        
        return widget
    
    def create_comparison_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        comparison_grid = QGridLayout()
        
        self.reference_label = QLabel("参考模型")
        self.reference_label.setAlignment(Qt.AlignCenter)
        self.reference_label.setMinimumSize(400, 300)
        self.reference_label.setStyleSheet("border: 2px solid gray;")
        
        self.comparison_label = QLabel("对比视图")
        self.comparison_label.setAlignment(Qt.AlignCenter)
        self.comparison_label.setMinimumSize(400, 300)
        self.comparison_label.setStyleSheet("border: 2px solid gray;")
        
        comparison_grid.addWidget(QLabel("参考模型"), 0, 0, alignment=Qt.AlignCenter)
        comparison_grid.addWidget(QLabel("对比视图"), 0, 1, alignment=Qt.AlignCenter)
        comparison_grid.addWidget(self.reference_label, 1, 0)
        comparison_grid.addWidget(self.comparison_label, 1, 1)
        
        layout.addLayout(comparison_grid)
        
        return widget
    
    def create_3d_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        info_label = QLabel("NeRF 三维密度场重建\n\n"
                           "使用多视角相机阵列进行物体三维重建\n"
                           "支持实时渲染和密度场可视化")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("font-size: 14px; padding: 20px;")
        
        self.density_label = QLabel("密度场可视化")
        self.density_label.setAlignment(Qt.AlignCenter)
        self.density_label.setMinimumSize(600, 400)
        self.density_label.setStyleSheet("border: 2px solid gray;")
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        
        layout.addWidget(info_label)
        layout.addWidget(self.density_label)
        layout.addWidget(self.progress_bar)
        
        return widget
    
    def create_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        control_group = QGroupBox("控制面板")
        control_layout = QVBoxLayout()
        
        load_reference_btn = QPushButton("加载参考模型")
        load_reference_btn.clicked.connect(self.load_reference)
        
        load_test_btn = QPushButton("加载测试图像")
        load_test_btn.clicked.connect(self.load_test_image)
        
        start_detection_btn = QPushButton("开始检测")
        start_detection_btn.clicked.connect(self.start_detection)
        
        save_result_btn = QPushButton("保存结果")
        save_result_btn.clicked.connect(self.save_results)
        
        control_layout.addWidget(load_reference_btn)
        control_layout.addWidget(load_test_btn)
        control_layout.addWidget(start_detection_btn)
        control_layout.addWidget(save_result_btn)
        
        control_group.setLayout(control_layout)
        layout.addWidget(control_group)
        
        threshold_group = QGroupBox("阈值设置")
        threshold_layout = QVBoxLayout()
        
        threshold_layout.addWidget(QLabel("检测阈值"))
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 100)
        self.threshold_slider.setValue(int(self.detector.threshold * 100))
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        threshold_layout.addWidget(self.threshold_slider)
        
        self.threshold_label = QLabel(f"{self.detector.threshold:.2f}")
        self.threshold_label.setAlignment(Qt.AlignCenter)
        threshold_layout.addWidget(self.threshold_label)
        
        threshold_layout.addWidget(QLabel("最小缺陷尺寸"))
        self.min_size_spin = QSpinBox()
        self.min_size_spin.setRange(1, 500)
        self.min_size_spin.setValue(self.detector.min_defect_size)
        self.min_size_spin.valueChanged.connect(self.on_min_size_changed)
        threshold_layout.addWidget(self.min_size_spin)
        
        threshold_layout.addWidget(QLabel("对比方法"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["difference", "ssim", "mse"])
        self.method_combo.setCurrentText(self.detector.comparison_method)
        self.method_combo.currentTextChanged.connect(self.on_method_changed)
        threshold_layout.addWidget(self.method_combo)
        
        threshold_group.setLayout(threshold_layout)
        layout.addWidget(threshold_group)
        
        stats_group = QGroupBox("检测统计")
        stats_layout = QVBoxLayout()
        
        self.stats_chart_label = QLabel("统计图")
        self.stats_chart_label.setAlignment(Qt.AlignCenter)
        self.stats_chart_label.setMinimumSize(280, 200)
        self.stats_chart_label.setStyleSheet("border: 1px solid gray;")
        stats_layout.addWidget(self.stats_chart_label)
        
        self.stats_info_label = QLabel("等待检测...")
        self.stats_info_label.setWordWrap(True)
        self.stats_info_label.setStyleSheet("padding: 10px; background-color: #f0f0f0;")
        stats_layout.addWidget(self.stats_info_label)
        
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)
        
        display_group = QGroupBox("显示选项")
        display_layout = QVBoxLayout()
        
        self.show_heatmap_check = QCheckBox("显示热力图")
        self.show_heatmap_check.setChecked(True)
        display_layout.addWidget(self.show_heatmap_check)
        
        self.show_bbox_check = QCheckBox("显示边界框")
        self.show_bbox_check.setChecked(True)
        display_layout.addWidget(self.show_bbox_check)
        
        display_group.setLayout(display_layout)
        layout.addWidget(display_group)
        
        layout.addStretch()
        
        return panel
    
    def load_reference(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择参考图像", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.reference_image = cv2.imread(file_path)
            self.reference_image = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2RGB)
            self.detector.set_reference_model(self.reference_image)
            
            self.display_image(self.reference_label, self.reference_image)
            print(f"参考模型已加载: {file_path}")
    
    def load_test_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择测试图像", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.test_image = cv2.imread(file_path)
            self.test_image = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2RGB)
            
            self.display_image(self.original_label, self.test_image)
            print(f"测试图像已加载: {file_path}")
    
    def start_detection(self):
        if self.reference_image is None:
            print("请先加载参考模型")
            return
        
        if self.test_image is None:
            print("请先加载测试图像")
            return
        
        if not self.processor_thread.isRunning():
            self.processor_thread.set_test_image(self.test_image)
            self.processor_thread.start()
    
    def on_frame_processed(self, output: Dict):
        if self.show_heatmap_check.isChecked():
            self.display_image(self.heatmap_label, output['heatmap'])
        
        if self.show_bbox_check.isChecked():
            self.display_image(self.bbox_label, output['bbox'])
        
        self.display_image(self.mask_label, output['mask'])
        self.display_image(self.stats_chart_label, output['stats_chart'])
        
        stats = output['statistics']
        stats_text = (
            f"缺陷数量: {stats['num_defects']}\n"
            f"总缺陷面积: {stats['total_defect_area']:.1f} px\n"
            f"平均缺陷面积: {stats['avg_defect_area']:.1f} px\n"
            f"严重(Critical): {stats['severity_counts']['critical']}\n"
            f"重要(Major): {stats['severity_counts']['major']}\n"
            f"轻微(Minor): {stats['severity_counts']['minor']}\n"
            f"综合评分: {stats['overall_score']:.3f}"
        )
        self.stats_info_label.setText(stats_text)
        
        if stats['num_defects'] > 0:
            comparison = self.visualizer.create_comparison_view(
                self.reference_image,
                self.test_image,
                output['mask'],
                output['results']['diff_map']
            )
            self.display_image(self.comparison_label, comparison)
        
        self.last_output = output
    
    def save_results(self):
        if hasattr(self, 'last_output') and self.last_output:
            dir_path = QFileDialog.getExistingDirectory(self, "选择保存目录")
            if dir_path:
                timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
                
                bbox_path = os.path.join(dir_path, f"detection_{timestamp}.png")
                cv2.imwrite(bbox_path, cv2.cvtColor(self.last_output['bbox'], cv2.COLOR_RGB2BGR))
                
                mask_path = os.path.join(dir_path, f"mask_{timestamp}.png")
                cv2.imwrite(mask_path, self.last_output['mask'])
                
                stats = self.last_output['statistics']
                stats_path = os.path.join(dir_path, f"stats_{timestamp}.txt")
                with open(stats_path, 'w') as f:
                    f.write("缺陷检测统计报告\n")
                    f.write("=" * 30 + "\n")
                    for key, value in stats.items():
                        f.write(f"{key}: {value}\n")
                
                print(f"结果已保存到: {dir_path}")
    
    def on_threshold_changed(self, value: int):
        threshold = value / 100.0
        self.detector.update_threshold(threshold)
        self.threshold_label.setText(f"{threshold:.2f}")
    
    def on_min_size_changed(self, value: int):
        self.detector.update_min_defect_size(value)
    
    def on_method_changed(self, method: str):
        self.detector.comparison_method = method
    
    def display_image(self, label: QLabel, image: np.ndarray):
        if image is None:
            return
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        h, w = image.shape[:2]
        bytes_per_line = 3 * w
        q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(scaled_pixmap)
    
    def update_display(self):
        pass
    
    def closeEvent(self, event):
        if self.processor_thread.isRunning():
            self.processor_thread.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = DefectDetectionUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
