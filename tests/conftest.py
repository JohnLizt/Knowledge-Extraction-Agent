"""pytest配置文件"""
import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def test_data_dir():
    """测试数据目录"""
    return Path("data")


@pytest.fixture(scope="session")
def test_pdf_path(test_data_dir):
    """测试PDF文件路径"""
    pdf_path = test_data_dir / "Y_L12_cn.pdf"
    if not pdf_path.exists():
        pytest.skip(f"测试PDF文件不存在: {pdf_path}")
    return pdf_path
