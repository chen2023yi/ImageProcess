from __future__ import annotations

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication


APP_STYLESHEET = """
QMainWindow {
    background: #F5F7FA;
}

QWidget {
    color: #172033;
    font-size: 13px;
}

QFrame#TopBar,
QFrame#StatusBar,
QFrame#Panel,
QFrame#InspectorPanel,
QFrame#PreviewPanel,
QFrame#PreviewToolbar {
    background: #FFFFFF;
    border: 1px solid #D9DEE7;
    border-radius: 8px;
}

QFrame#PreviewWorkspace {
    background: transparent;
    border: 0;
}

QFrame#TopBar {
    background: #FFFFFF;
    border-radius: 0;
    border-left: 0;
    border-right: 0;
    border-top: 0;
}

QFrame#StatusBar {
    border-radius: 0;
    border-left: 0;
    border-right: 0;
    border-bottom: 0;
}

QLabel#AppTitle {
    color: #172033;
    font-size: 19px;
    font-weight: 600;
}

QLabel#HeaderSubtitle {
    color: #667085;
    font-size: 12px;
}

QLabel#HeaderLabel {
    color: #344054;
    font-size: 12px;
    font-weight: 600;
}

QLabel#HeaderBrandMark {
    background: #2563EB;
    border-radius: 10px;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    qproperty-alignment: AlignCenter;
}

QFrame#HeaderCard {
    background: #FFFFFF;
    border: 1px solid #E4E7EC;
    border-radius: 8px;
}

QLabel#HeaderIcon {
    background: #EFF6FF;
    border: 1px solid #DBEAFE;
    border-radius: 6px;
    color: #2563EB;
    font-size: 10px;
    font-weight: 700;
    qproperty-alignment: AlignCenter;
}

QLabel#HeaderFileName {
    color: #172033;
    font-size: 13px;
    font-weight: 600;
}

QLabel#HeaderColorBadge {
    background: #ECFDF3;
    border: 1px solid #ABEFC6;
    border-radius: 7px;
    color: #067647;
    font-size: 12px;
    font-weight: 600;
    padding: 8px 12px;
}

QLabel#SectionTitle,
QLabel#PreviewTitle {
    color: #172033;
    font-size: 13px;
    font-weight: 600;
}

QLabel#PreviewTitle {
    font-size: 14px;
}

QLabel#PreviewToolbarLabel {
    color: #344054;
    font-size: 12px;
    font-weight: 600;
}

QLabel#PreviewSizeBadge,
QLabel#PreviewZoomValue {
    background: #F2F4F7;
    border: 1px solid #E4E7EC;
    border-radius: 6px;
    color: #475467;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 8px;
}

QLabel#MutedText,
QLabel#MetaLabel,
QLabel#StatusText {
    color: #667085;
    font-size: 12px;
}

QLabel#Badge {
    background: #ECFDF3;
    border: 1px solid #ABEFC6;
    border-radius: 6px;
    color: #067647;
    font-size: 12px;
    padding: 4px 8px;
}

QLabel#StatusReady {
    color: #079455;
    font-size: 12px;
    font-weight: 600;
}

QLabel#StatusWaiting {
    color: #667085;
    font-size: 12px;
    font-weight: 600;
}

QLabel#StatusDone {
    color: #2563EB;
    font-size: 12px;
    font-weight: 600;
}

QLabel#StatusBlocked {
    color: #98A2B3;
    font-size: 12px;
    font-weight: 600;
}

QFrame#WorkflowStep,
QFrame#WorkflowStepActive {
    background: #FFFFFF;
    border: 1px solid #E4E7EC;
    border-radius: 8px;
}

QFrame#WorkflowStepActive {
    background: #F8FBFF;
    border-color: #93C5FD;
}

QLabel#WorkflowNumber,
QLabel#WorkflowNumberActive {
    background: #F2F4F7;
    border-radius: 17px;
    color: #667085;
    font-size: 13px;
    font-weight: 700;
    qproperty-alignment: AlignCenter;
}

QLabel#WorkflowNumberActive {
    background: #2563EB;
    color: #FFFFFF;
}

QLabel#WorkflowStepTitle {
    color: #172033;
    font-size: 13px;
    font-weight: 600;
}

QPushButton {
    background: #FFFFFF;
    border: 1px solid #D0D5DD;
    border-radius: 6px;
    color: #172033;
    font-size: 13px;
    font-weight: 600;
    min-height: 32px;
    padding: 7px 10px;
}

QPushButton:hover {
    background: #F8FAFC;
    border-color: #B8C0CC;
}

QPushButton:pressed {
    background: #EEF2F6;
}

QPushButton:disabled {
    background: #F8FAFC;
    border-color: #EEF2F6;
    color: #B8C0CC;
}

QPushButton#PrimaryButton {
    background: #2563EB;
    border-color: #2563EB;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 700;
    min-height: 36px;
    padding: 8px 12px;
}

QPushButton#HeaderExportButton {
    background: #2563EB;
    border-color: #2563EB;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 700;
    min-height: 38px;
    padding: 9px 18px;
}

QPushButton#HeaderExportButton:hover {
    background: #1D4ED8;
    border-color: #1D4ED8;
}

QPushButton#HeaderExportButton:disabled {
    background: #F8FAFC;
    border-color: #EEF2F6;
    color: #B8C0CC;
}

QPushButton#PreviewToolButton {
    background: #FFFFFF;
    border: 1px solid #D0D5DD;
    border-radius: 6px;
    color: #344054;
    font-size: 12px;
    font-weight: 600;
    min-height: 30px;
    padding: 6px 10px;
}

QPushButton#PreviewToolButton:hover {
    background: #F8FAFC;
    border-color: #98A2B3;
}

QPushButton#PreviewToolButton:disabled {
    background: #F9FAFB;
    border-color: #E4E7EC;
    color: #98A2B3;
}

QPushButton#PrimaryButton:hover {
    background: #1D4ED8;
    border-color: #1D4ED8;
}

QPushButton#PrimaryButton:disabled {
    background: #F8FAFC;
    border-color: #EEF2F6;
    color: #B8C0CC;
}

QPushButton#SuccessButton {
    background: #16A34A;
    border-color: #16A34A;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 700;
    min-height: 36px;
    padding: 8px 12px;
}

QPushButton#SuccessButton:hover {
    background: #15803D;
    border-color: #15803D;
}

QPushButton#SuccessButton:disabled {
    background: #F8FAFC;
    border-color: #EEF2F6;
    color: #B8C0CC;
}

QPushButton#DropButton {
    border-style: dashed;
    border-color: #98A2B3;
    color: #344054;
    min-height: 64px;
}

QLineEdit,
QComboBox,
QSpinBox {
    background: #FFFFFF;
    border: 1px solid #D0D5DD;
    border-radius: 6px;
    color: #172033;
    min-height: 32px;
    padding: 6px 8px;
}

QComboBox:disabled,
QSpinBox:disabled {
    background: #F2F4F7;
    color: #98A2B3;
}

QComboBox QAbstractItemView {
    background: #FFFFFF;
    border: 1px solid #D0D5DD;
    border-radius: 6px;
    color: #172033;
    outline: 0;
    padding: 4px;
    selection-background-color: #EFF6FF;
    selection-color: #172033;
}

QComboBox QAbstractItemView::item {
    background: #FFFFFF;
    color: #172033;
    min-height: 28px;
    padding: 6px 8px;
}

QComboBox QAbstractItemView::item:hover,
QComboBox QAbstractItemView::item:selected {
    background: #EFF6FF;
    color: #172033;
}

QScrollArea#SettingsScroll {
    background: transparent;
    border: 0;
}

QWidget#InspectorSectionBody {
    background: transparent;
}

QFrame#InspectorSection,
QScrollArea#SettingsScroll QFrame#InspectorSection {
    background: #FFFFFF;
    border: 1px solid #E4E7EC;
    border-radius: 8px;
}

QFrame#InspectorSectionPrimary,
QScrollArea#SettingsScroll QFrame#InspectorSectionPrimary {
    background: #F8FBFF;
    border: 1px solid #93C5FD;
    border-radius: 8px;
}

QLabel#InspectorSectionTitle {
    color: #172033;
    font-size: 14px;
    font-weight: 700;
    min-height: 28px;
}

QFrame#InspectorSectionPrimary QLabel#InspectorSectionTitle {
    color: #1D4ED8;
}

QLabel#FormLabel {
    color: #344054;
    font-size: 12px;
    font-weight: 700;
}

QFrame#InspectorFormRow,
QFrame#InspectorSliderRow,
QFrame#InspectorSwatchRow {
    background: transparent;
    border: 0;
    min-height: 48px;
}

QFrame#InspectorSwatchRow {
    min-height: 46px;
}

QFrame#InspectorSliderRow {
    min-height: 50px;
}

QPushButton#SectionToggleButton {
    background: #FFFFFF;
    border: 1px solid #E4E7EC;
    border-radius: 12px;
    color: #475467;
    font-size: 12px;
    font-weight: 600;
    min-height: 24px;
    padding: 3px 10px;
}

QPushButton#SectionToggleButton:hover {
    background: #F8FAFC;
    border-color: #CBD5E1;
}

QPushButton#SectionToggleButton:checked {
    background: #EFF6FF;
    border-color: #93C5FD;
    color: #1D4ED8;
}

QScrollBar:vertical {
    background: transparent;
    margin: 0;
    width: 8px;
}

QScrollBar::handle:vertical {
    background: #CBD5E1;
    border-radius: 4px;
    min-height: 32px;
}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {
    height: 0;
}

QSlider::groove:horizontal {
    background: #E4E7EC;
    border-radius: 3px;
    height: 6px;
}

QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 1px solid #98A2B3;
    border-radius: 8px;
    height: 16px;
    margin: -5px 0;
    width: 16px;
}

QMessageBox {
    background: #FFFFFF;
}
"""


def apply_theme(app: QApplication) -> None:
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(APP_STYLESHEET)
