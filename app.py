import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd

try:
    from streamlit_extras.metric_cards import style_metric_cards
    HAS_METRIC_CARDS = True
except ImportError:
    HAS_METRIC_CARDS = False
    def style_metric_cards():
        pass
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import plotly
import plotly.io as pio
from plotly.colors import n_colors, qualitative
import io
import base64
from io import BytesIO
from openpyxl import Workbook
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import numpy as np
from datetime import datetime
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(layout="wide", page_title="数据分析工具", page_icon="📊")

def local_css(file_name):
    with open(file_name, "r", encoding="utf-8") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("style.css")

THEMES = {
    "modern_blue": {
        "name": "现代蓝",
        "colors": ['#007AFF', '#5AC8FA', '#34C759', '#FF9500', '#FF3B30', '#AF52DE'],
        "bg_color": '#f0f0f4',
        "paper_bgcolor": '#ffffff',
        "grid_color": 'rgba(0, 122, 255, 0.1)',
        "font_color": '#1D3557'
    },
    "dark": {
        "name": "深色",
        "colors": ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe'],
        "bg_color": '#1a1a2e',
        "paper_bgcolor": '#16213e',
        "grid_color": 'rgba(102, 126, 234, 0.2)',
        "font_color": '#e0e0e0'
    },
    "warm": {
        "name": "暖色调",
        "colors": ['#FF6B6B', '#FFA07A', '#FFD93D', '#6BCB77', '#4D96FF', '#9B59B6'],
        "bg_color": '#FFF5E6',
        "paper_bgcolor": '#ffffff',
        "grid_color": 'rgba(255, 107, 107, 0.1)',
        "font_color": '#2C3E50'
    },
    "green": {
        "name": "绿色系",
        "colors": ['#11998e', '#38ef7d', '#00b09b', '#96c93d', '#a8e063', '#56ab2f'],
        "bg_color": '#E8F5E9',
        "paper_bgcolor": '#ffffff',
        "grid_color": 'rgba(17, 153, 142, 0.1)',
        "font_color": '#1B5E20'
    }
}

def read_file(file):
    try:
        file_extension = file.name.split('.')[-1].lower()
        if file_extension == 'csv':
            data = pd.read_csv(file)
        elif file_extension in ['xlsx', 'xls']:
            excel_file = pd.ExcelFile(file)
            sheet_name = st.selectbox("选择工作表", excel_file.sheet_names, key=f"sheet_{file.name}")
            data = pd.read_excel(file, sheet_name=sheet_name)
        elif file_extension == 'json':
            data = pd.read_json(file)
        else:
            st.error(f"不支持的文件格式：{file_extension}")
            return None, None
        
        for col in data.columns:
            if data[col].dtype == 'object':
                try:
                    data[col] = pd.to_datetime(data[col])
                except:
                    pass
        
        return data, sheet_name if file_extension in ['xlsx', 'xls'] else None
    except Exception as e:
        st.error(f"读取文件时出错：{str(e)}")
        return None, None

def save_template(template_data, template_name, template_type="theme"):
    try:
        template_dir = "templates"
        import os
        if not os.path.exists(template_dir):
            os.makedirs(template_dir)
        
        filename = f"{template_dir}/{template_type}_{template_name}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(template_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        st.error(f"保存模板时出错：{str(e)}")
        return False

def load_template(template_name, template_type="theme"):
    try:
        template_dir = "templates"
        filename = f"{template_dir}/{template_type}_{template_name}.json"
        with open(filename, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        return None

def list_templates(template_type="theme"):
    try:
        template_dir = "templates"
        import os
        if not os.path.exists(template_dir):
            return []
        
        templates = []
        for file in os.listdir(template_dir):
            if file.startswith(f"{template_type}_") and file.endswith(".json"):
                template_name = file.replace(f"{template_type}_", "").replace(".json", "")
                templates.append(template_name)
        return templates
    except:
        return []

def detect_outliers(data, column, method='iqr'):
    if method == 'iqr':
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    elif method == 'zscore':
        z_scores = np.abs(stats.zscore(data[column].dropna()))
        outliers = data[z_scores > 3]
        return outliers, -3, 3
    return pd.DataFrame(), None, None

def calculate_correlation_significance(data, numeric_columns):
    corr_matrix = data[numeric_columns].corr()
    p_matrix = pd.DataFrame()
    
    for col1 in numeric_columns:
        p_values = []
        for col2 in numeric_columns:
            if col1 == col2:
                p_values.append(1.0)
            else:
                valid_data = data[[col1, col2]].dropna()
                if len(valid_data) > 2:
                    corr, p_val = stats.pearsonr(valid_data[col1], valid_data[col2])
                    p_values.append(p_val)
                else:
                    p_values.append(1.0)
        p_matrix[col1] = p_values
    
    p_matrix.index = numeric_columns
    return corr_matrix, p_matrix

def get_significance_label(p_value):
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return ''

def time_series_aggregation(data, date_column, value_column, freq='M'):
    if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        data[date_column] = pd.to_datetime(data[date_column])
    
    data_agg = data.set_index(date_column)[value_column].resample(freq).agg(['sum', 'mean', 'count', 'min', 'max'])
    data_agg.columns = ['总和', '平均值', '计数', '最小值', '最大值']
    return data_agg

def calculate_trend(data, column):
    x = np.arange(len(data))
    y = data[column].values
    
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    
    trend_data = pd.DataFrame({
        'x': x,
        '实际值': y,
        '趋势线': p(x)
    })
    
    slope = z[0]
    intercept = z[1]
    
    return trend_data, slope, intercept

def create_pivot_table(data, index_col, columns_col, values_col, aggfunc='sum'):
    pivot = pd.pivot_table(
        data,
        index=index_col,
        columns=columns_col,
        values=values_col,
        aggfunc=aggfunc,
        fill_value=0
    )
    return pivot

def main():
    with st.sidebar:
        selected = option_menu(
            menu_title="主菜单",
            options=["数据概览", "数据清洗", "数据分析", "可视化", "高级分析", "模板管理", "数据对比", "使用说明"],
            icons=["table", "tools", "bar-chart", "graph-up", "gear-fill", "palette", "arrows-collapse", "question-circle"],
            menu_icon="cast",
            default_index=0,
        )
    
    if 'theme' not in st.session_state:
        st.session_state['theme'] = THEMES['modern_blue']
    
    if 'filters' not in st.session_state:
        st.session_state['filters'] = {}
    
    if 'drill_down_level' not in st.session_state:
        st.session_state['drill_down_level'] = 0
    
    if 'drill_down_path' not in st.session_state:
        st.session_state['drill_down_path'] = []
    
    if selected == "数据概览":
        data_overview()
    elif selected == "数据清洗":
        data_cleaning()
    elif selected == "数据分析":
        data_analysis()
    elif selected == "可视化":
        data_visualization()
    elif selected == "高级分析":
        advanced_analysis()
    elif selected == "模板管理":
        template_management()
    elif selected == "数据对比":
        data_comparison()
    elif selected == "使用说明":
        show_instructions()

def data_overview():
    st.title("数据概览")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_file = st.file_uploader("选择文件", type=["csv", "xlsx", "xls", "json"])
    
    with col2:
        if st.button("重置数据"):
            if 'data' in st.session_state:
                del st.session_state['data']
            if 'filters' in st.session_state:
                st.session_state['filters'] = {}
            st.success("数据已重置")
    
    if uploaded_file is not None:
        data, sheet_name = read_file(uploaded_file)
        if data is not None:
            st.success(f"文件读取成功{' - 工作表: ' + sheet_name if sheet_name else ''}")
            st.session_state['data'] = data
            st.session_state['original_data'] = data.copy()
    
    if 'data' in st.session_state:
        data = st.session_state['data']
        
        st.markdown("### 全局筛选器 (联动所有图表)")
        filter_cols = st.columns(4)
        
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns
        date_columns = data.select_dtypes(include=['datetime64']).columns
        
        for i, col in enumerate(categorical_columns[:4]):
            with filter_cols[i % 4]:
                unique_values = ['全部'] + sorted(data[col].dropna().unique().tolist())
                selected_val = st.selectbox(
                    f"筛选 {col}",
                    unique_values,
                    key=f"filter_{col}"
                )
                if selected_val != '全部':
                    st.session_state['filters'][col] = selected_val
                elif col in st.session_state['filters']:
                    del st.session_state['filters'][col]
        
        if st.button("应用筛选"):
            filtered_data = st.session_state['original_data'].copy()
            for col, val in st.session_state['filters'].items():
                filtered_data = filtered_data[filtered_data[col] == val]
            st.session_state['data'] = filtered_data
            st.success(f"筛选已应用，剩余 {len(filtered_data)} 行数据")
        
        if st.button("清除筛选"):
            st.session_state['data'] = st.session_state['original_data'].copy()
            st.session_state['filters'] = {}
            st.success("筛选已清除")
        
        st.markdown("---")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("行数", data.shape[0])
        with col2:
            st.metric("列数", data.shape[1])
        with col3:
            st.metric("缺失值数", data.isnull().sum().sum())
        with col4:
            duplicate_count = data.duplicated().sum()
            st.metric("重复行数", duplicate_count)
        
        style_metric_cards()
        
        tab1, tab2, tab3, tab4 = st.tabs(["数据预览", "数据类型", "统计摘要", "缺失值分析"])
        
        with tab1:
            st.subheader("数据预览")
            rows_to_show = st.slider("显示行数", 5, min(100, len(data)), 10)
            st.dataframe(data.head(rows_to_show), use_container_width=True)
        
        with tab2:
            st.subheader("数据类型")
            dtype_df = pd.DataFrame({
                '列名': data.columns,
                '数据类型': data.dtypes.astype(str).values,
                '非空值数量': data.count().values,
                '唯一值数量': data.nunique().values
            })
            st.dataframe(dtype_df, use_container_width=True)
        
        with tab3:
            st.subheader("统计摘要")
            numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
            if len(numeric_columns) > 0:
                st.dataframe(data[numeric_columns].describe(), use_container_width=True)
            else:
                st.info("没有数值列可用于统计摘要")
        
        with tab4:
            st.subheader("缺失值分析")
            missing_data = pd.DataFrame({
                '列名': data.columns,
                '缺失值数量': data.isnull().sum().values,
                '缺失值比例': (data.isnull().sum() / len(data) * 100).round(2).values
            })
            missing_data = missing_data[missing_data['缺失值数量'] > 0].sort_values('缺失值数量', ascending=False)
            if len(missing_data) > 0:
                st.dataframe(missing_data, use_container_width=True)
                
                fig = px.bar(missing_data, x='列名', y='缺失值比例', 
                             title='缺失值比例分布',
                             color='缺失值比例',
                             color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("数据中没有缺失值！")
        
        st.subheader("数据导出")
        export_format = st.radio("选择导出格式", ["CSV", "Excel"], horizontal=True)
        if st.button("导出数据"):
            if export_format == "CSV":
                csv = data.to_csv(index=False)
                b64 = base64.b64encode(csv.encode()).decode()
                href = f'<a href="data:file/csv;base64,{b64}" download="exported_data.csv">下载 CSV 文件</a>'
            else:
                towrite = BytesIO()
                data.to_excel(towrite, index=False, engine="openpyxl")
                towrite.seek(0)
                b64 = base64.b64encode(towrite.read()).decode()
                href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="exported_data.xlsx">下载 Excel 文件</a>'
            st.markdown(href, unsafe_allow_html=True)

def data_cleaning():
    st.title("数据清洗")
    if 'data' not in st.session_state:
        st.warning("请先在数据概览页面上传数据")
        return
    
    data = st.session_state['data']
    
    st.markdown("### 🤖 一键智能清洗")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        auto_remove_duplicates = st.checkbox("自动删除重复行", value=True)
    with col2:
        auto_handle_missing = st.checkbox("自动处理缺失值", value=True)
    with col3:
        auto_detect_outliers = st.checkbox("检测异常值", value=True)
    with col4:
        outlier_method = st.selectbox("异常值检测方法", ["IQR法", "Z-score法"])
    
    if st.button("🚀 执行智能清洗"):
        cleaning_report = {}
        
        if auto_remove_duplicates:
            original_rows = len(data)
            data = data.drop_duplicates()
            removed_duplicates = original_rows - len(data)
            cleaning_report['重复行'] = f"删除了 {removed_duplicates} 行"
        
        if auto_handle_missing:
            numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
            categorical_columns = data.select_dtypes(include=['object']).columns
            
            missing_before = data.isnull().sum().sum()
            
            for col in numeric_columns:
                if data[col].isnull().any():
                    data[col].fillna(data[col].median(), inplace=True)
            
            for col in categorical_columns:
                if data[col].isnull().any():
                    data[col].fillna(data[col].mode()[0], inplace=True)
            
            missing_after = data.isnull().sum().sum()
            cleaning_report['缺失值'] = f"处理了 {missing_before - missing_after} 个缺失值"
        
        if auto_detect_outliers:
            method = 'iqr' if outlier_method == "IQR法" else 'zscore'
            numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
            
            all_outliers = set()
            for col in numeric_columns:
                outliers, _, _ = detect_outliers(data, col, method)
                all_outliers.update(outliers.index.tolist())
            
            cleaning_report['异常值'] = f"检测到 {len(all_outliers)} 个潜在异常值（未自动删除）"
        
        st.session_state['data'] = data
        st.session_state['cleaning_report'] = cleaning_report
        
        st.success("智能清洗完成！")
        st.markdown("### 清洗报告")
        for key, value in cleaning_report.items():
            st.write(f"- **{key}**: {value}")
    
    st.markdown("---")
    st.markdown("### 手动清洗选项")
    
    tab1, tab2, tab3, tab4 = st.tabs(["重复值处理", "缺失值处理", "异常值处理", "数据转换"])
    
    with tab1:
        st.subheader("重复值处理")
        duplicate_count = data.duplicated().sum()
        
        if duplicate_count > 0:
            st.warning(f"发现 {duplicate_count} 行重复数据")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("删除所有重复行"):
                    original_rows = len(data)
                    data = data.drop_duplicates()
                    st.session_state['data'] = data
                    st.success(f"删除了 {original_rows - len(data)} 行重复数据")
            
            with col2:
                subset_cols = st.multiselect("选择列来检测重复值", data.columns)
                if subset_cols and st.button("基于选定列删除重复"):
                    original_rows = len(data)
                    data = data.drop_duplicates(subset=subset_cols)
                    st.session_state['data'] = data
                    st.success(f"删除了 {original_rows - len(data)} 行重复数据")
        else:
            st.success("没有发现重复数据")
    
    with tab2:
        st.subheader("缺失值处理")
        missing_columns = data.columns[data.isnull().any()].tolist()
        
        if missing_columns:
            for column in missing_columns:
                st.markdown(f"**{column}** - 缺失值: {data[column].isnull().sum()} ({(data[column].isnull().sum()/len(data)*100):.2f}%)")
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    if pd.api.types.is_numeric_dtype(data[column]):
                        method = st.selectbox(f"处理方法 - {column}", 
                                             ["保持不变", "删除", "填充平均值", "填充中位数", "填充众数", "填充指定值"],
                                             key=f"missing_{column}")
                    else:
                        method = st.selectbox(f"处理方法 - {column}", 
                                             ["保持不变", "删除", "填充众数", "填充指定值"],
                                             key=f"missing_{column}")
                
                with col2:
                    if method == "删除":
                        if st.button(f"删除 {column} 缺失行", key=f"drop_{column}"):
                            data = data.dropna(subset=[column])
                            st.session_state['data'] = data
                            st.success("已删除")
                    elif method == "填充平均值":
                        if st.button(f"用平均值填充 {column}", key=f"mean_{column}"):
                            data[column].fillna(data[column].mean(), inplace=True)
                            st.session_state['data'] = data
                            st.success("已填充")
                    elif method == "填充中位数":
                        if st.button(f"用中位数填充 {column}", key=f"median_{column}"):
                            data[column].fillna(data[column].median(), inplace=True)
                            st.session_state['data'] = data
                            st.success("已填充")
                    elif method == "填充众数":
                        if st.button(f"用众数填充 {column}", key=f"mode_{column}"):
                            data[column].fillna(data[column].mode()[0], inplace=True)
                            st.session_state['data'] = data
                            st.success("已填充")
                    elif method == "填充指定值":
                        fill_value = st.text_input(f"输入填充值 - {column}", key=f"custom_{column}")
                        if fill_value and st.button(f"应用填充 - {column}", key=f"apply_{column}"):
                            if pd.api.types.is_numeric_dtype(data[column]):
                                try:
                                    fill_value = float(fill_value)
                                except:
                                    st.error("请输入有效数字")
                                    continue
                            data[column].fillna(fill_value, inplace=True)
                            st.session_state['data'] = data
                            st.success("已填充")
        else:
            st.success("没有缺失值需要处理")
    
    with tab3:
        st.subheader("异常值处理")
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_columns) > 0:
            col1, col2 = st.columns(2)
            with col1:
                outlier_col = st.selectbox("选择列检测异常值", numeric_columns)
            with col2:
                outlier_method = st.selectbox("检测方法", ["IQR法", "Z-score法"])
            
            method = 'iqr' if outlier_method == "IQR法" else 'zscore'
            outliers, lower_bound, upper_bound = detect_outliers(data, outlier_col, method)
            
            if len(outliers) > 0:
                st.warning(f"在 {outlier_col} 中检测到 {len(outliers)} 个异常值")
                st.write(f"范围: {lower_bound:.2f} - {upper_bound:.2f}")
                
                st.dataframe(outliers[[outlier_col]], use_container_width=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("删除异常值"):
                        data = data.drop(outliers.index)
                        st.session_state['data'] = data
                        st.success("已删除异常值")
                with col2:
                    if st.button("用边界值替换"):
                        data.loc[data[outlier_col] < lower_bound, outlier_col] = lower_bound
                        data.loc[data[outlier_col] > upper_bound, outlier_col] = upper_bound
                        st.session_state['data'] = data
                        st.success("已用边界值替换")
                with col3:
                    if st.button("用中位数替换"):
                        median_val = data[outlier_col].median()
                        data.loc[outliers.index, outlier_col] = median_val
                        st.session_state['data'] = data
                        st.success("已用中位数替换")
            else:
                st.success("未检测到异常值")
        else:
            st.info("没有数值列可用于异常值检测")
    
    with tab4:
        st.subheader("数据转换")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**列操作**")
            columns_to_drop = st.multiselect("选择要删除的列", data.columns)
            if columns_to_drop and st.button("删除选定列"):
                data = data.drop(columns=columns_to_drop)
                st.session_state['data'] = data
                st.success("已删除列")
            
            st.markdown("**重命名列**")
            col_to_rename = st.selectbox("选择列重命名", data.columns)
            new_name = st.text_input("输入新名称")
            if new_name and st.button("重命名"):
                data = data.rename(columns={col_to_rename: new_name})
                st.session_state['data'] = data
                st.success("已重命名")
        
        with col2:
            st.markdown("**类型转换**")
            col_to_convert = st.selectbox("选择列转换类型", data.columns)
            target_type = st.selectbox("目标类型", ["自动检测", "字符串", "整数", "浮点数", "日期时间"])
            
            if st.button("转换类型"):
                try:
                    if target_type == "字符串":
                        data[col_to_convert] = data[col_to_convert].astype(str)
                    elif target_type == "整数":
                        data[col_to_convert] = pd.to_numeric(data[col_to_convert], downcast='integer')
                    elif target_type == "浮点数":
                        data[col_to_convert] = pd.to_numeric(data[col_to_convert], downcast='float')
                    elif target_type == "日期时间":
                        data[col_to_convert] = pd.to_datetime(data[col_to_convert])
                    else:
                        data[col_to_convert] = data[col_to_convert].convert_dtypes()
                    
                    st.session_state['data'] = data
                    st.success(f"已将 {col_to_convert} 转换为 {data[col_to_convert].dtype}")
                except Exception as e:
                    st.error(f"转换失败: {str(e)}")
    
    st.markdown("---")
    st.subheader("交互式数据编辑")
    edited_df = st.data_editor(st.session_state['data'], num_rows="dynamic")
    if st.button("保存编辑"):
        st.session_state['data'] = edited_df
        st.success("数据编辑已保存")
    
    st.markdown("---")
    st.subheader("保存/加载清洗模板")
    
    col1, col2 = st.columns(2)
    
    with col1:
        template_name = st.text_input("模板名称", value="my_cleaning_template")
        if st.button("保存当前清洗模板"):
            template_data = {
                'cleaning_steps': st.session_state.get('cleaning_report', {}),
                'timestamp': datetime.now().isoformat()
            }
            if save_template(template_data, template_name, "cleaning"):
                st.success(f"模板 '{template_name}' 已保存")
    
    with col2:
        saved_templates = list_templates("cleaning")
        if saved_templates:
            load_template_name = st.selectbox("选择模板加载", saved_templates)
            if st.button("加载模板"):
                loaded_data = load_template(load_template_name, "cleaning")
                if loaded_data:
                    st.info(f"模板 '{load_template_name}' 已加载")
                    st.json(loaded_data)
        else:
            st.info("暂无保存的清洗模板")

def data_analysis():
    st.title("数据分析")
    if 'data' not in st.session_state:
        st.warning("请先在数据概览页面上传数据")
        return
    
    data = st.session_state['data']
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "描述性统计", "相关性分析", "时间序列分析", "透视表", "分组分析"
    ])
    
    with tab1:
        st.subheader("描述性统计")
        
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns
        
        if len(numeric_columns) > 0:
            st.markdown("**数值列统计**")
            desc_stats = data[numeric_columns].describe()
            
            additional_stats = pd.DataFrame({
                '偏度': data[numeric_columns].skew(),
                '峰度': data[numeric_columns].kurtosis(),
                '方差': data[numeric_columns].var(),
                '变异系数': data[numeric_columns].std() / data[numeric_columns].mean()
            })
            
            full_stats = pd.concat([desc_stats, additional_stats.T])
            st.dataframe(full_stats, use_container_width=True)
            
            st.markdown("**分布可视化**")
            col_to_plot = st.selectbox("选择列查看分布", numeric_columns, key="dist_col")
            
            fig = make_subplots(rows=1, cols=2, subplot_titles=("直方图", "箱线图"))
            
            fig.add_trace(
                go.Histogram(x=data[col_to_plot], name="直方图", nbinsx=30),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Box(y=data[col_to_plot], name="箱线图"),
                row=1, col=2
            )
            
            fig.update_layout(height=400, showlegend=False,
                             title_text=f"{col_to_plot} 的分布分析")
            st.plotly_chart(fig, use_container_width=True)
        
        if len(categorical_columns) > 0:
            st.markdown("**分类列统计**")
            cat_col = st.selectbox("选择分类列", categorical_columns, key="cat_col")
            
            value_counts = data[cat_col].value_counts()
            value_percent = data[cat_col].value_counts(normalize=True) * 100
            
            cat_stats = pd.DataFrame({
                '计数': value_counts,
                '百分比': value_percent.round(2)
            })
            st.dataframe(cat_stats, use_container_width=True)
            
            fig = px.bar(value_counts, title=f'{cat_col} 分布',
                        color=value_counts.values, color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("相关性分析（含显著性标注）")
        
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_columns) < 2:
            st.warning("数据集中数值列不足两列，无法进行相关性分析。")
        else:
            corr_matrix, p_matrix = calculate_correlation_significance(data, numeric_columns)
            
            st.markdown("**相关系数矩阵**")
            st.dataframe(corr_matrix.round(4), use_container_width=True)
            
            st.markdown("**P值矩阵（显著性检验）**")
            st.dataframe(p_matrix.round(4), use_container_width=True)
            
            st.markdown("**相关性热力图（含显著性标注）**")
            
            annot_matrix = corr_matrix.round(2).astype(str)
            for i in range(len(numeric_columns)):
                for j in range(len(numeric_columns)):
                    p_val = p_matrix.iloc[i, j]
                    sig_label = get_significance_label(p_val)
                    annot_matrix.iloc[i, j] = f"{annot_matrix.iloc[i, j]}{sig_label}"
            
            fig = px.imshow(corr_matrix, 
                           text_auto=False,
                           aspect="auto", 
                           color_continuous_scale='RdBu_r', 
                           zmin=-1, 
                           zmax=1,
                           labels=dict(color="相关系数"))
            
            fig.update_traces(
                text=annot_matrix.values,
                texttemplate="%{text}",
                textfont={"size": 12}
            )
            
            fig.update_layout(
                coloraxis_colorbar=dict(
                    title="相关系数",
                    tickvals=[-1, -0.5, 0, 0.5, 1],
                    ticktext=["-1", "-0.5", "0", "0.5", "1"]
                ),
                title="相关性热力图（* p<0.05, ** p<0.01, *** p<0.001）"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("**显著性标注说明**:")
            st.write("- `***` : p < 0.001 (极显著)")
            st.write("- `**` : p < 0.01 (非常显著)")
            st.write("- `*` : p < 0.05 (显著)")
            st.write("- 无标记 : p >= 0.05 (不显著)")
            
            st.markdown("---")
            st.markdown("**详细相关性分析**")
            col1 = st.selectbox("选择变量1", numeric_columns)
            col2 = st.selectbox("选择变量2", [c for c in numeric_columns if c != col1])
            
            valid_data = data[[col1, col2]].dropna()
            if len(valid_data) > 2:
                corr, p_val = stats.pearsonr(valid_data[col1], valid_data[col2])
                
                col_metric1, col_metric2, col_metric3 = st.columns(3)
                with col_metric1:
                    st.metric("相关系数", f"{corr:.4f}")
                with col_metric2:
                    st.metric("P值", f"{p_val:.4f}")
                with col_metric3:
                    significance = "极显著 ***" if p_val < 0.001 else \
                                   "非常显著 **" if p_val < 0.01 else \
                                   "显著 *" if p_val < 0.05 else "不显著"
                    st.metric("显著性", significance)
                
                fig = px.scatter(valid_data, x=col1, y=col2, 
                                trendline="ols",
                                title=f'{col1} vs {col2} 散点图')
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("时间序列分析")
        
        date_columns = data.select_dtypes(include=['datetime64']).columns.tolist()
        for col in data.columns:
            if col not in date_columns:
                try:
                    pd.to_datetime(data[col])
                    date_columns.append(col)
                except:
                    pass
        
        if not date_columns:
            st.warning("未检测到日期时间列，请先在数据清洗中转换日期列。")
        else:
            numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                date_col = st.selectbox("选择日期列", date_columns)
            with col2:
                value_col = st.selectbox("选择数值列", numeric_columns)
            with col3:
                freq_option = st.selectbox("聚合周期", 
                                           ["按日", "按周", "按月", "按季度", "按年"])
            
            freq_map = {
                "按日": "D",
                "按周": "W",
                "按月": "M",
                "按季度": "Q",
                "按年": "Y"
            }
            
            freq = freq_map[freq_option]
            
            if not pd.api.types.is_datetime64_any_dtype(data[date_col]):
                data[date_col] = pd.to_datetime(data[date_col])
            
            aggregated_data = time_series_aggregation(data, date_col, value_col, freq)
            
            st.markdown("**聚合数据**")
            st.dataframe(aggregated_data, use_container_width=True)
            
            st.markdown("**趋势分析**")
            trend_data, slope, intercept = calculate_trend(aggregated_data.reset_index(), '总和')
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=aggregated_data.index,
                y=aggregated_data['总和'],
                mode='lines+markers',
                name='实际值',
                line=dict(color='#007AFF', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=aggregated_data.index,
                y=trend_data['趋势线'],
                mode='lines',
                name='趋势线',
                line=dict(color='#FF6B6B', width=2, dash='dash')
            ))
            
            trend_direction = "上升" if slope > 0 else "下降"
            fig.update_layout(
                title=f'{value_col} 时间序列分析（趋势: {trend_direction}, 斜率: {slope:.2f}）',
                xaxis_title='日期',
                yaxis_title=value_col,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("趋势方向", trend_direction)
            with col_m2:
                st.metric("斜率", f"{slope:.4f}")
            with col_m3:
                st.metric("截距", f"{intercept:.4f}")
            
            if len(aggregated_data) >= 24:
                st.markdown("**季节性分解**")
                try:
                    result = seasonal_decompose(aggregated_data['总和'], model='additive', period=12)
                    
                    fig_decomp = make_subplots(rows=4, cols=1, 
                                               subplot_titles=('观测值', '趋势', '季节性', '残差'))
                    
                    fig_decomp.add_trace(go.Scatter(x=result.observed.index, y=result.observed, name='观测值'), row=1, col=1)
                    fig_decomp.add_trace(go.Scatter(x=result.trend.index, y=result.trend, name='趋势'), row=2, col=1)
                    fig_decomp.add_trace(go.Scatter(x=result.seasonal.index, y=result.seasonal, name='季节性'), row=3, col=1)
                    fig_decomp.add_trace(go.Scatter(x=result.resid.index, y=result.resid, name='残差'), row=4, col=1)
                    
                    fig_decomp.update_layout(height=800, title_text='时间序列季节性分解')
                    st.plotly_chart(fig_decomp, use_container_width=True)
                except Exception as e:
                    st.warning(f"季节性分解失败: {str(e)}")
    
    with tab4:
        st.subheader("交互式透视表")
        
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns.tolist()
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        if len(categorical_columns) < 1 or len(numeric_columns) < 1:
            st.warning("需要至少一个分类列和一个数值列来创建透视表。")
        else:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                index_col = st.selectbox("行 (Index)", categorical_columns)
            with col2:
                columns_col = st.selectbox("列 (Columns)", ["无"] + categorical_columns)
            with col3:
                values_col = st.selectbox("值 (Values)", numeric_columns)
            with col4:
                agg_func = st.selectbox("聚合函数", ["求和", "平均值", "计数", "最大值", "最小值", "中位数"])
            
            agg_func_map = {
                "求和": "sum",
                "平均值": "mean",
                "计数": "count",
                "最大值": "max",
                "最小值": "min",
                "中位数": "median"
            }
            
            try:
                if columns_col == "无":
                    pivot = pd.pivot_table(
                        data,
                        index=index_col,
                        values=values_col,
                        aggfunc=agg_func_map[agg_func],
                        fill_value=0
                    ).reset_index()
                else:
                    pivot = create_pivot_table(
                        data,
                        index_col,
                        columns_col,
                        values_col,
                        agg_func_map[agg_func]
                    )
                
                st.markdown("**透视表结果**")
                st.dataframe(pivot, use_container_width=True)
                
                st.markdown("**透视表可视化**")
                chart_type = st.radio("图表类型", ["柱状图", "折线图", "热力图"], horizontal=True)
                
                if chart_type == "热力图":
                    fig = px.imshow(pivot if columns_col != "无" else pivot.set_index(index_col),
                                   title=f'{agg_func} of {values_col} by {index_col}',
                                   color_continuous_scale='Viridis')
                else:
                    if columns_col == "无":
                        if chart_type == "柱状图":
                            fig = px.bar(pivot, x=index_col, y=values_col,
                                        title=f'{agg_func} of {values_col} by {index_col}')
                        else:
                            fig = px.line(pivot, x=index_col, y=values_col, markers=True,
                                         title=f'{agg_func} of {values_col} by {index_col}')
                    else:
                        pivot_melted = pivot.reset_index().melt(id_vars=index_col)
                        if chart_type == "柱状图":
                            fig = px.bar(pivot_melted, x=index_col, y='value', color=columns_col, barmode='group',
                                        title=f'{agg_func} of {values_col} by {index_col} and {columns_col}')
                        else:
                            fig = px.line(pivot_melted, x=index_col, y='value', color=columns_col, markers=True,
                                         title=f'{agg_func} of {values_col} by {index_col} and {columns_col}')
                
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"创建透视表时出错: {str(e)}")
    
    with tab5:
        st.subheader("分组分析")
        
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns.tolist()
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        if len(categorical_columns) > 0 and len(numeric_columns) > 0:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                group_col = st.selectbox("分组列", categorical_columns, key="group_col")
            with col2:
                agg_col = st.selectbox("聚合列", numeric_columns, key="agg_col")
            with col3:
                agg_func = st.selectbox("聚合函数", 
                                        ["平均值", "总和", "最大值", "最小值", "计数", "中位数", "标准差"],
                                        key="agg_func_group")
            
            agg_func_map = {
                "平均值": "mean",
                "总和": "sum",
                "最大值": "max",
                "最小值": "min",
                "计数": "count",
                "中位数": "median",
                "标准差": "std"
            }
            
            grouped_data = data.groupby(group_col)[agg_col].agg(agg_func_map[agg_func]).reset_index()
            grouped_data = grouped_data.sort_values(by=agg_col, ascending=False)
            
            st.dataframe(grouped_data, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_bar = px.bar(grouped_data, x=group_col, y=agg_col,
                                title=f'{group_col} 分组的 {agg_col} {agg_func}',
                                color=group_col)
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                fig_pie = px.pie(grouped_data, names=group_col, values=agg_col,
                                 title=f'{agg_col} 按 {group_col} 分布')
                st.plotly_chart(fig_pie, use_container_width=True)

def data_visualization():
    st.title("数据可视化")
    if 'data' not in st.session_state:
        st.warning("请先在数据概览页面上传数据")
        return
    
    data = st.session_state['data']
    
    theme = st.session_state.get('theme', THEMES['modern_blue'])
    colors = theme['colors']
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "基础图表", "组合图表", "多子图并排", "图表下钻"
    ])
    
    numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
    categorical_columns = data.select_dtypes(include=['object']).columns
    
    with tab1:
        st.subheader("基础图表")
        
        chart_type = st.selectbox("选择图表类型", 
                                  ["散点图", "线图", "柱状图", "箱线图", "直方图", "饼图", "热力图", "面积图", "漏斗图"])
        
        if len(numeric_columns) == 0:
            st.warning("数据集中没有数值列，无法进行可视化。")
        else:
            x_column = None
            y_column = None
            column = None
            
            if chart_type in ["散点图", "线图", "柱状图", "面积图"]:
                col1, col2, col3 = st.columns(3)
                with col1:
                    x_column = st.selectbox("选择X轴", data.columns, key=f"x_{chart_type}")
                with col2:
                    y_column = st.selectbox("选择Y轴", numeric_columns, key=f"y_{chart_type}")
                with col3:
                    color_column = st.selectbox("选择颜色列（可选）", ["无"] + list(categorical_columns), key=f"color_{chart_type}")
                
                if chart_type == "散点图":
                    fig = px.scatter(data, x=x_column, y=y_column, 
                                    color=color_column if color_column != "无" else None,
                                    color_discrete_sequence=colors)
                elif chart_type == "线图":
                    fig = px.line(data, x=x_column, y=y_column, 
                                 color=color_column if color_column != "无" else None,
                                 color_discrete_sequence=colors,
                                 markers=True)
                elif chart_type == "柱状图":
                    fig = px.bar(data, x=x_column, y=y_column, 
                                color=color_column if color_column != "无" else None,
                                color_discrete_sequence=colors)
                elif chart_type == "面积图":
                    fig = px.area(data, x=x_column, y=y_column, 
                                 color=color_column if color_column != "无" else None,
                                 color_discrete_sequence=colors)
            
            elif chart_type in ["箱线图", "直方图"]:
                col1, col2 = st.columns(2)
                with col1:
                    column = st.selectbox("选择列", numeric_columns, key=f"col_{chart_type}")
                with col2:
                    box_color = st.selectbox("颜色列（可选）", ["无"] + list(categorical_columns), key=f"box_color")
                
                if chart_type == "箱线图":
                    fig = px.box(data, y=column, 
                                color=box_color if box_color != "无" else None,
                                color_discrete_sequence=colors)
                else:
                    fig = px.histogram(data, x=column, nbins=30, marginal="box", 
                                      color_discrete_sequence=colors)
                    fig.update_traces(opacity=0.75)
                    fig.update_layout(bargap=0.1)
            
            elif chart_type == "饼图":
                if len(categorical_columns) == 0:
                    st.warning("数据集中没有分类列，无法创建饼图。")
                else:
                    col1, col2 = st.columns(2)
                    with col1:
                        column = st.selectbox("选择分类列", categorical_columns, key="pie_cat")
                    with col2:
                        pie_values = st.selectbox("选择数值列（可选）", ["计数"] + list(numeric_columns), key="pie_val")
                    
                    if pie_values == "计数":
                        value_counts = data[column].value_counts()
                        fig = px.pie(values=value_counts.values, names=value_counts.index, 
                                    title=f'{column} 的分布',
                                    color_discrete_sequence=colors)
                    else:
                        pie_data = data.groupby(column)[pie_values].sum().reset_index()
                        fig = px.pie(pie_data, values=pie_values, names=column, 
                                    title=f'{pie_values} 按 {column} 分布',
                                    color_discrete_sequence=colors)
            
            elif chart_type == "漏斗图":
                if len(categorical_columns) == 0:
                    st.warning("数据集中没有分类列，无法创建漏斗图。")
                else:
                    col1, col2 = st.columns(2)
                    with col1:
                        funnel_cat = st.selectbox("选择阶段列", categorical_columns, key="funnel_cat")
                    with col2:
                        funnel_val = st.selectbox("选择数值列", numeric_columns, key="funnel_val")
                    
                    funnel_data = data.groupby(funnel_cat)[funnel_val].sum().reset_index()
                    funnel_data = funnel_data.sort_values(by=funnel_val, ascending=False)
                    
                    fig = px.funnel(funnel_data, x=funnel_val, y=funnel_cat,
                                   title=f'{funnel_val} 漏斗图',
                                   color_discrete_sequence=colors)
            
            elif chart_type == "热力图":
                if len(numeric_columns) < 2:
                    st.warning("数据集中数值列不足两列，无法创建热力图。")
                else:
                    corr_matrix = data[numeric_columns].corr()
                    fig = px.imshow(corr_matrix, 
                                   text_auto=True, 
                                   aspect="auto", 
                                   color_continuous_scale='RdBu_r',
                                   zmin=-1, 
                                   zmax=1,
                                   labels=dict(color="相关系数"))
            
            if 'fig' in locals():
                fig.update_layout(
                    title={
                        'text': f"{chart_type}",
                        'y': 0.95,
                        'x': 0.5,
                        'xanchor': 'center',
                        'yanchor': 'top',
                        'font': dict(size=20, color=theme['font_color'])
                    },
                    font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto", size=12),
                    plot_bgcolor=theme['bg_color'],
                    paper_bgcolor=theme['paper_bgcolor'],
                    xaxis=dict(showgrid=True, gridcolor=theme['grid_color']),
                    yaxis=dict(showgrid=True, gridcolor=theme['grid_color'])
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    fig_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
                    b64 = base64.b64encode(fig_json.encode()).decode()
                    href = f'<a href="data:application/json;base64,{b64}" download="chart.json">下载图表数据 (JSON)</a>'
                    st.markdown(href, unsafe_allow_html=True)
                
                with col2:
                    if st.button("保存图表配置到模板"):
                        template_name = st.text_input("模板名称", value="my_chart")
                        chart_config = {
                            'chart_type': chart_type,
                            'x_column': x_column,
                            'y_column': y_column,
                            'color_column': color_column if 'color_column' in locals() else None,
                            'theme': theme
                        }
                        if save_template(chart_config, template_name, "chart"):
                            st.success(f"图表模板 '{template_name}' 已保存")
    
    with tab2:
        st.subheader("组合图表")
        
        comb_chart_type = st.radio("选择组合图表类型", 
                                   ["双轴图（柱状+线图）", "双轴图（双柱状）", "双轴图（双线图）"],
                                   horizontal=True)
        
        if len(numeric_columns) >= 2:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                x_col = st.selectbox("X轴", data.columns, key="comb_x")
            with col2:
                y1_col = st.selectbox("Y轴1（主坐标轴）", numeric_columns, key="comb_y1")
            with col3:
                y2_col = st.selectbox("Y轴2（次坐标轴）", [c for c in numeric_columns if c != y1_col], key="comb_y2")
            with col4:
                agg_type = st.selectbox("聚合方式", ["原始数据", "按X轴求和", "按X轴求平均"], key="comb_agg")
            
            if agg_type == "按X轴求和":
                plot_data = data.groupby(x_col)[[y1_col, y2_col]].sum().reset_index()
            elif agg_type == "按X轴求平均":
                plot_data = data.groupby(x_col)[[y1_col, y2_col]].mean().reset_index()
            else:
                plot_data = data
            
            fig_comb = make_subplots(specs=[[{"secondary_y": True}]])
            
            if comb_chart_type == "双轴图（柱状+线图）":
                fig_comb.add_trace(
                    go.Bar(x=plot_data[x_col], y=plot_data[y1_col], name=y1_col, marker_color=colors[0]),
                    secondary_y=False,
                )
                
                fig_comb.add_trace(
                    go.Scatter(x=plot_data[x_col], y=plot_data[y2_col], name=y2_col, 
                              mode='lines+markers', line=dict(color=colors[1], width=3)),
                    secondary_y=True,
                )
            
            elif comb_chart_type == "双轴图（双柱状）":
                fig_comb.add_trace(
                    go.Bar(x=plot_data[x_col], y=plot_data[y1_col], name=y1_col, marker_color=colors[0]),
                    secondary_y=False,
                )
                
                fig_comb.add_trace(
                    go.Bar(x=plot_data[x_col], y=plot_data[y2_col], name=y2_col, marker_color=colors[1]),
                    secondary_y=True,
                )
            
            else:
                fig_comb.add_trace(
                    go.Scatter(x=plot_data[x_col], y=plot_data[y1_col], name=y1_col, 
                              mode='lines+markers', line=dict(color=colors[0], width=3)),
                    secondary_y=False,
                )
                
                fig_comb.add_trace(
                    go.Scatter(x=plot_data[x_col], y=plot_data[y2_col], name=y2_col, 
                              mode='lines+markers', line=dict(color=colors[1], width=3)),
                    secondary_y=True,
                )
            
            fig_comb.update_layout(
                title_text=f"双轴组合图表: {y1_col} vs {y2_col}",
                xaxis_title=x_col,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            fig_comb.update_yaxes(title_text=y1_col, secondary_y=False)
            fig_comb.update_yaxes(title_text=y2_col, secondary_y=True)
            
            st.plotly_chart(fig_comb, use_container_width=True)
            
            st.markdown("**自定义双轴图配置**")
            col1, col2 = st.columns(2)
            with col1:
                y1_type = st.selectbox(f"{y1_col} 图表类型", ["柱状图", "折线图", "面积图"])
            with col2:
                y2_type = st.selectbox(f"{y2_col} 图表类型", ["柱状图", "折线图", "面积图"])
            
            if st.button("生成自定义双轴图"):
                fig_custom = make_subplots(specs=[[{"secondary_y": True}]])
                
                def add_trace(fig, x, y, name, chart_type, color, secondary_y):
                    if chart_type == "柱状图":
                        fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=color), secondary_y=secondary_y)
                    elif chart_type == "折线图":
                        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode='lines+markers', 
                                                line=dict(color=color, width=3)), secondary_y=secondary_y)
                    else:
                        fig.add_trace(go.Scatter(x=x, y=y, name=name, fill='tozeroy',
                                                line=dict(color=color)), secondary_y=secondary_y)
                
                add_trace(fig_custom, plot_data[x_col], plot_data[y1_col], y1_col, y1_type, colors[0], False)
                add_trace(fig_custom, plot_data[x_col], plot_data[y2_col], y2_col, y2_type, colors[1], True)
                
                fig_custom.update_layout(
                    title_text=f"自定义双轴组合图表",
                    xaxis_title=x_col,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                fig_custom.update_yaxes(title_text=y1_col, secondary_y=False)
                fig_custom.update_yaxes(title_text=y2_col, secondary_y=True)
                
                st.plotly_chart(fig_custom, use_container_width=True)
        else:
            st.warning("需要至少两个数值列来创建双轴图")
    
    with tab3:
        st.subheader("多子图并排")
        
        if len(numeric_columns) >= 1:
            col1, col2 = st.columns(2)
            
            with col1:
                subplot_layout = st.selectbox("子图布局", ["1x2", "2x1", "2x2", "1x3", "3x1"])
            with col2:
                x_col_sub = st.selectbox("共同X轴", data.columns, key="sub_x")
            
            layout_map = {
                "1x2": (1, 2),
                "2x1": (2, 1),
                "2x2": (2, 2),
                "1x3": (1, 3),
                "3x1": (3, 1)
            }
            
            rows, cols = layout_map[subplot_layout]
            num_subplots = rows * cols
            
            available_charts = numeric_columns.tolist()
            selected_cols = st.multiselect(f"选择最多 {num_subplots} 个数值列", 
                                           available_charts,
                                           default=available_charts[:min(num_subplots, len(available_charts))])
            
            if len(selected_cols) > 0:
                chart_types = {}
                for i, col in enumerate(selected_cols[:num_subplots]):
                    chart_types[col] = st.selectbox(f"{col} - 图表类型", 
                                                    ["折线图", "柱状图", "面积图", "散点图"],
                                                    key=f"subplot_type_{i}")
                
                if st.button("生成多子图"):
                    fig_subplots = make_subplots(rows=rows, cols=cols, 
                                                 subplot_titles=selected_cols[:num_subplots])
                    
                    plot_idx = 0
                    for row in range(1, rows + 1):
                        for col in range(1, cols + 1):
                            if plot_idx < len(selected_cols):
                                current_col = selected_cols[plot_idx]
                                chart_type = chart_types[current_col]
                                
                                if chart_type == "折线图":
                                    trace = go.Scatter(x=data[x_col_sub], y=data[current_col], 
                                                      mode='lines+markers', name=current_col)
                                elif chart_type == "柱状图":
                                    trace = go.Bar(x=data[x_col_sub], y=data[current_col], name=current_col)
                                elif chart_type == "面积图":
                                    trace = go.Scatter(x=data[x_col_sub], y=data[current_col], 
                                                      fill='tozeroy', name=current_col)
                                else:
                                    trace = go.Scatter(x=data[x_col_sub], y=data[current_col], 
                                                      mode='markers', name=current_col)
                                
                                fig_subplots.add_trace(trace, row=row, col=col)
                                plot_idx += 1
                    
                    fig_subplots.update_layout(
                        height=400 * rows,
                        title_text="多子图分析",
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig_subplots, use_container_width=True)
        else:
            st.warning("需要数值列来创建多子图")
    
    with tab4:
        st.subheader("图表下钻明细查看")
        
        if len(categorical_columns) >= 1 and len(numeric_columns) >= 1:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                drill_categories = st.multiselect("选择下钻层级（按顺序）", 
                                                  categorical_columns,
                                                  default=categorical_columns[:2] if len(categorical_columns) >= 2 else categorical_columns[:1])
            with col2:
                drill_value = st.selectbox("选择聚合数值列", numeric_columns, key="drill_val")
            with col3:
                drill_agg = st.selectbox("聚合函数", ["求和", "平均值", "计数", "最大值", "最小值"])
            
            agg_map = {"求和": "sum", "平均值": "mean", "计数": "count", 
                      "最大值": "max", "最小值": "min"}
            
            if len(drill_categories) > 0:
                current_level = st.session_state.get('drill_down_level', 0)
                drill_path = st.session_state.get('drill_down_path', [])
                
                st.info(f"当前层级: {current_level + 1}/{len(drill_categories)}")
                if drill_path:
                    st.write(f"下钻路径: {' → '.join(drill_path)}")
                
                if current_level == 0:
                    if st.button("🔄 重置下钻"):
                        st.session_state['drill_down_level'] = 0
                        st.session_state['drill_down_path'] = []
                        st.rerun()
                
                current_category = drill_categories[current_level]
                
                drill_data = data.copy()
                for i, (cat, val) in enumerate(zip(drill_categories[:current_level], drill_path)):
                    drill_data = drill_data[drill_data[cat] == val]
                
                aggregated = drill_data.groupby(current_category)[drill_value].agg(agg_map[drill_agg]).reset_index()
                aggregated = aggregated.sort_values(by=drill_value, ascending=False)
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    fig_drill = px.bar(aggregated, x=current_category, y=drill_value,
                                       color=current_category,
                                       title=f'{drill_agg} of {drill_value} by {current_category}',
                                       text_auto=True)
                    
                    st.plotly_chart(fig_drill, use_container_width=True)
                
                with col2:
                    st.markdown(f"**点击下方数据进行下钻**")
                    
                    for idx, row in aggregated.iterrows():
                        category_value = row[current_category]
                        metric_value = row[drill_value]
                        
                        col_btn1, col_btn2 = st.columns([3, 1])
                        with col_btn1:
                            st.write(f"**{category_value}**: {metric_value:,.2f}")
                        
                        with col_btn2:
                            if current_level < len(drill_categories) - 1:
                                if st.button(f"下钻 ▼", key=f"drill_{idx}_{current_level}"):
                                    st.session_state['drill_down_level'] = current_level + 1
                                    st.session_state['drill_down_path'] = drill_path + [category_value]
                                    st.rerun()
                            else:
                                if st.button(f"查看明细 🔍", key=f"detail_{idx}"):
                                    st.session_state['show_detail'] = category_value
                                    st.session_state['detail_data'] = drill_data[drill_data[current_category] == category_value]
                
                if current_level > 0:
                    if st.button("⬆️ 返回上一级"):
                        st.session_state['drill_down_level'] = current_level - 1
                        st.session_state['drill_down_path'] = drill_path[:-1]
                        st.rerun()
                
                if st.session_state.get('show_detail'):
                    st.markdown("---")
                    st.markdown(f"### 明细数据: {st.session_state['show_detail']}")
                    
                    detail_df = st.session_state.get('detail_data', pd.DataFrame())
                    if not detail_df.empty:
                        st.dataframe(detail_df, use_container_width=True)
                        
                        st.metric("明细记录数", len(detail_df))
                        
                        if st.button("关闭明细"):
                            st.session_state['show_detail'] = None
                            st.session_state['detail_data'] = None
                            st.rerun()

def advanced_analysis():
    st.title("高级分析")
    if 'data' not in st.session_state:
        st.warning("请先在数据概览页面上传数据")
        return
    
    data = st.session_state['data']
    
    tab1, tab2, tab3 = st.tabs(["聚类分析", "数据分组聚合", "高级统计"])
    
    with tab1:
        st.subheader("K-Means 聚类分析")
        
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_columns) >= 2:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                cluster_cols = st.multiselect("选择用于聚类的列", numeric_columns, 
                                              default=numeric_columns[:2])
            with col2:
                n_clusters = st.slider("聚类数量", 2, 10, 3)
            with col3:
                scale_data = st.checkbox("标准化数据", value=True)
            
            if len(cluster_cols) >= 2:
                try:
                    cluster_data = data[cluster_cols].dropna()
                    
                    if scale_data:
                        scaler = StandardScaler()
                        cluster_data_scaled = scaler.fit_transform(cluster_data)
                    else:
                        cluster_data_scaled = cluster_data.values
                    
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    clusters = kmeans.fit_predict(cluster_data_scaled)
                    
                    cluster_data['Cluster'] = clusters.astype(str)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_cluster = px.scatter(cluster_data, 
                                                 x=cluster_cols[0], 
                                                 y=cluster_cols[1],
                                                 color='Cluster',
                                                 title=f'K-Means 聚类结果 (n={n_clusters})',
                                                 color_discrete_sequence=qualitative.Plotly)
                        st.plotly_chart(fig_cluster, use_container_width=True)
                    
                    with col2:
                        cluster_stats = cluster_data.groupby('Cluster')[cluster_cols].agg(['mean', 'count'])
                        st.markdown("**聚类统计**")
                        st.dataframe(cluster_stats, use_container_width=True)
                    
                    st.markdown("**聚类中心**")
                    centers = pd.DataFrame(kmeans.cluster_centers_, columns=cluster_cols)
                    centers['Cluster'] = [f'Cluster {i}' for i in range(n_clusters)]
                    st.dataframe(centers, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"聚类分析失败: {str(e)}")
    
    with tab2:
        st.subheader("高级数据分组聚合")
        
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns.tolist()
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        if len(categorical_columns) > 0 and len(numeric_columns) > 0:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                group_cols = st.multiselect("选择分组列（可多选）", categorical_columns, 
                                            default=categorical_columns[:1] if len(categorical_columns) >= 1 else [])
            with col2:
                value_cols = st.multiselect("选择聚合列（可多选）", numeric_columns,
                                           default=numeric_columns[:1] if len(numeric_columns) >= 1 else [])
            with col3:
                agg_funcs = st.multiselect("选择聚合函数", 
                                           ["sum", "mean", "count", "min", "max", "std", "median"],
                                           default=["sum", "mean"])
            
            if group_cols and value_cols and agg_funcs:
                try:
                    grouped = data.groupby(group_cols)[value_cols].agg(agg_funcs)
                    grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
                    grouped = grouped.reset_index()
                    
                    st.markdown("**分组聚合结果**")
                    st.dataframe(grouped, use_container_width=True)
                    
                    if len(group_cols) == 1 and len(value_cols) >= 1:
                        st.markdown("**可视化**")
                        chart_col1, chart_col2 = st.columns(2)
                        
                        with chart_col1:
                            fig_bar = px.bar(grouped, x=group_cols[0], 
                                            y=[f"{v}_sum" for v in value_cols if f"{v}_sum" in grouped.columns],
                                            title=f"按 {group_cols[0]} 分组的总和",
                                            barmode='group')
                            st.plotly_chart(fig_bar, use_container_width=True)
                        
                        with chart_col2:
                            if len(value_cols) >= 2:
                                fig_scatter = px.scatter(grouped, 
                                                         x=f"{value_cols[0]}_sum", 
                                                         y=f"{value_cols[1]}_sum",
                                                         color=group_cols[0] if group_cols else None,
                                                         size=f"{value_cols[0]}_count" if f"{value_cols[0]}_count" in grouped.columns else None,
                                                         title=f"{value_cols[0]} vs {value_cols[1]} 散点图")
                                st.plotly_chart(fig_scatter, use_container_width=True)
                except Exception as e:
                    st.error(f"分组聚合失败: {str(e)}")
    
    with tab3:
        st.subheader("高级统计分析")
        
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_columns) >= 1:
            st.markdown("**单样本T检验**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                test_col = st.selectbox("选择测试列", numeric_columns)
            with col2:
                test_value = st.number_input("测试值 (μ₀)", value=0.0)
            with col3:
                alternative = st.selectbox("备择假设", ["不等于", "大于", "小于"])
            
            alt_map = {"不等于": "two-sided", "大于": "greater", "小于": "less"}
            
            if st.button("执行T检验"):
                try:
                    valid_data = data[test_col].dropna()
                    t_stat, p_value = stats.ttest_1samp(valid_data, test_value, alternative=alt_map[alternative])
                    
                    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
                    with col_res1:
                        st.metric("T统计量", f"{t_stat:.4f}")
                    with col_res2:
                        st.metric("P值", f"{p_value:.4f}")
                    with col_res3:
                        st.metric("样本均值", f"{valid_data.mean():.4f}")
                    with col_res4:
                        conclusion = "拒绝原假设 (p<0.05)" if p_value < 0.05 else "不拒绝原假设"
                        st.metric("结论", conclusion)
                except Exception as e:
                    st.error(f"T检验失败: {str(e)}")
            
            st.markdown("---")
            st.markdown("**方差分析 (ANOVA)**")
            
            categorical_columns = data.select_dtypes(include=['object', 'category']).columns.tolist()
            
            if len(categorical_columns) > 0 and len(numeric_columns) >= 1:
                col1, col2 = st.columns(2)
                with col1:
                    anova_cat = st.selectbox("选择分组列", categorical_columns)
                with col2:
                    anova_num = st.selectbox("选择数值列", numeric_columns, key="anova_num")
                
                if st.button("执行ANOVA"):
                    try:
                        groups = [group[anova_num].dropna().values for name, group in data.groupby(anova_cat)]
                        groups = [g for g in groups if len(g) > 0]
                        
                        if len(groups) >= 2:
                            f_stat, p_value = stats.f_oneway(*groups)
                            
                            col_a1, col_a2, col_a3 = st.columns(3)
                            with col_a1:
                                st.metric("F统计量", f"{f_stat:.4f}")
                            with col_a2:
                                st.metric("P值", f"{p_value:.4f}")
                            with col_a3:
                                conclusion = "组间差异显著 (p<0.05)" if p_value < 0.05 else "组间差异不显著"
                                st.metric("结论", conclusion)
                        else:
                            st.warning("需要至少两个有数据的组")
                    except Exception as e:
                        st.error(f"ANOVA失败: {str(e)}")

def template_management():
    st.title("模板管理")
    
    tab1, tab2, tab3 = st.tabs(["主题模板", "图表模板", "清洗模板"])
    
    with tab1:
        st.subheader("主题模板管理")
        
        st.markdown("**内置主题**")
        theme_cols = st.columns(2)
        
        for i, (theme_key, theme_data) in enumerate(THEMES.items()):
            with theme_cols[i % 2]:
                st.markdown(f"**{theme_data['name']}**")
                st.write(f"主色调: {', '.join(theme_data['colors'][:3])}")
                if st.button(f"应用 {theme_data['name']}", key=f"apply_{theme_key}"):
                    st.session_state['theme'] = theme_data
                    st.success(f"已应用 {theme_data['name']} 主题")
        
        st.markdown("---")
        st.markdown("**自定义主题**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            custom_theme_name = st.text_input("主题名称", value="my_custom_theme")
            
            st.markdown("**选择颜色**")
            color1 = st.color_picker("颜色1", value="#007AFF")
            color2 = st.color_picker("颜色2", value="#5AC8FA")
            color3 = st.color_picker("颜色3", value="#34C759")
            color4 = st.color_picker("颜色4", value="#FF9500")
            color5 = st.color_picker("颜色5", value="#FF3B30")
            color6 = st.color_picker("颜色6", value="#AF52DE")
        
        with col2:
            st.markdown("**背景设置**")
            bg_color = st.color_picker("背景色", value="#f0f0f4")
            paper_bgcolor = st.color_picker("纸张背景色", value="#ffffff")
            grid_color = st.color_picker("网格线颜色", value="rgba(0, 122, 255, 0.1)")
            font_color = st.color_picker("字体颜色", value="#1D3557")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("预览主题"):
                custom_theme = {
                    'name': custom_theme_name,
                    'colors': [color1, color2, color3, color4, color5, color6],
                    'bg_color': bg_color,
                    'paper_bgcolor': paper_bgcolor,
                    'grid_color': grid_color,
                    'font_color': font_color
                }
                
                st.markdown("**主题预览**")
                sample_data = pd.DataFrame({
                    '类别': ['A', 'B', 'C', 'D', 'E'],
                    '数值': [25, 40, 30, 50, 45]
                })
                
                fig_preview = px.bar(sample_data, x='类别', y='数值',
                                    color='类别',
                                    color_discrete_sequence=custom_theme['colors'])
                
                fig_preview.update_layout(
                    plot_bgcolor=custom_theme['bg_color'],
                    paper_bgcolor=custom_theme['paper_bgcolor'],
                    font=dict(color=custom_theme['font_color'])
                )
                
                st.plotly_chart(fig_preview, use_container_width=True)
        
        with col_btn2:
            if st.button("保存自定义主题"):
                custom_theme = {
                    'name': custom_theme_name,
                    'colors': [color1, color2, color3, color4, color5, color6],
                    'bg_color': bg_color,
                    'paper_bgcolor': paper_bgcolor,
                    'grid_color': grid_color,
                    'font_color': font_color
                }
                
                if save_template(custom_theme, custom_theme_name, "theme"):
                    st.success(f"主题 '{custom_theme_name}' 已保存")
        
        st.markdown("---")
        st.markdown("**已保存的主题**")
        
        saved_themes = list_templates("theme")
        if saved_themes:
            for theme_name in saved_themes:
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.write(f"📁 {theme_name}")
                with col2:
                    if st.button(f"应用", key=f"load_theme_{theme_name}"):
                        loaded_theme = load_template(theme_name, "theme")
                        if loaded_theme:
                            st.session_state['theme'] = loaded_theme
                            st.success(f"已加载主题: {theme_name}")
                with col3:
                    if st.button(f"删除", key=f"del_theme_{theme_name}"):
                        import os
                        try:
                            os.remove(f"templates/theme_{theme_name}.json")
                            st.success(f"已删除主题: {theme_name}")
                        except:
                            st.error("删除失败")
        else:
            st.info("暂无保存的自定义主题")
    
    with tab2:
        st.subheader("图表模板管理")
        
        saved_charts = list_templates("chart")
        if saved_charts:
            for chart_name in saved_charts:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"📊 {chart_name}")
                    loaded_chart = load_template(chart_name, "chart")
                    if loaded_chart:
                        st.json(loaded_chart)
                with col2:
                    if st.button(f"删除", key=f"del_chart_{chart_name}"):
                        import os
                        try:
                            os.remove(f"templates/chart_{chart_name}.json")
                            st.success(f"已删除图表模板: {chart_name}")
                        except:
                            st.error("删除失败")
        else:
            st.info("暂无保存的图表模板，请在可视化页面保存图表配置")
    
    with tab3:
        st.subheader("清洗模板管理")
        
        saved_cleaning = list_templates("cleaning")
        if saved_cleaning:
            for cleaning_name in saved_cleaning:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"🧹 {cleaning_name}")
                    loaded_cleaning = load_template(cleaning_name, "cleaning")
                    if loaded_cleaning:
                        st.json(loaded_cleaning)
                with col2:
                    if st.button(f"删除", key=f"del_cleaning_{cleaning_name}"):
                        import os
                        try:
                            os.remove(f"templates/cleaning_{cleaning_name}.json")
                            st.success(f"已删除清洗模板: {cleaning_name}")
                        except:
                            st.error("删除失败")
        else:
            st.info("暂无保存的清洗模板，请在数据清洗页面保存清洗配置")

def data_comparison():
    st.title("多文件/多工作表数据对比")
    
    st.markdown("### 上传多个文件进行对比")
    
    uploaded_files = st.file_uploader("选择多个文件", 
                                       type=["csv", "xlsx", "xls", "json"],
                                       accept_multiple_files=True)
    
    if 'comparison_data' not in st.session_state:
        st.session_state['comparison_data'] = {}
    
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state['comparison_data']:
                try:
                    file_extension = file.name.split('.')[-1].lower()
                    if file_extension == 'csv':
                        data = pd.read_csv(file)
                        st.session_state['comparison_data'][file.name] = {
                            'data': data,
                            'sheets': {file.name: data}
                        }
                    elif file_extension in ['xlsx', 'xls']:
                        excel_file = pd.ExcelFile(file)
                        sheets_data = {}
                        for sheet in excel_file.sheet_names:
                            sheets_data[sheet] = pd.read_excel(file, sheet_name=sheet)
                        st.session_state['comparison_data'][file.name] = {
                            'data': sheets_data[excel_file.sheet_names[0]],
                            'sheets': sheets_data
                        }
                    elif file_extension == 'json':
                        data = pd.read_json(file)
                        st.session_state['comparison_data'][file.name] = {
                            'data': data,
                            'sheets': {file.name: data}
                        }
                except Exception as e:
                    st.error(f"读取 {file.name} 时出错: {str(e)}")
    
    if len(st.session_state['comparison_data']) > 0:
        st.markdown("---")
        st.markdown("### 已加载的文件")
        
        files_to_remove = []
        for file_name, file_info in st.session_state['comparison_data'].items():
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.markdown(f"**📄 {file_name}**")
                st.write(f"行数: {file_info['data'].shape[0]}, 列数: {file_info['data'].shape[1]}")
            with col2:
                if len(file_info['sheets']) > 1:
                    selected_sheet = st.selectbox(f"选择工作表", 
                                                  list(file_info['sheets'].keys()),
                                                  key=f"sheet_select_{file_name}")
                    if selected_sheet:
                        st.session_state['comparison_data'][file_name]['data'] = file_info['sheets'][selected_sheet]
            with col3:
                if st.button(f"移除", key=f"remove_{file_name}"):
                    files_to_remove.append(file_name)
        
        for file_name in files_to_remove:
            del st.session_state['comparison_data'][file_name]
        
        if st.button("清空所有对比数据"):
            st.session_state['comparison_data'] = {}
            st.success("已清空所有对比数据")
        
        st.markdown("---")
        st.markdown("### 数据对比")
        
        comparison_type = st.radio("选择对比方式", 
                                   ["基本信息对比", "统计摘要对比", "列结构对比", "自定义对比"],
                                   horizontal=True)
        
        if comparison_type == "基本信息对比":
            st.markdown("**文件基本信息对比**")
            
            info_data = []
            for file_name, file_info in st.session_state['comparison_data'].items():
                data = file_info['data']
                info_data.append({
                    '文件名': file_name,
                    '行数': data.shape[0],
                    '列数': data.shape[1],
                    '缺失值总数': data.isnull().sum().sum(),
                    '重复行数': data.duplicated().sum(),
                    '内存占用 (MB)': round(data.memory_usage(deep=True).sum() / 1024 / 1024, 2)
                })
            
            info_df = pd.DataFrame(info_data)
            st.dataframe(info_df, use_container_width=True)
            
            fig_info = make_subplots(rows=2, cols=2,
                                     subplot_titles=('行数对比', '列数对比', '缺失值对比', '内存占用对比'))
            
            fig_info.add_trace(
                go.Bar(x=info_df['文件名'], y=info_df['行数'], name='行数', marker_color='#007AFF'),
                row=1, col=1
            )
            
            fig_info.add_trace(
                go.Bar(x=info_df['文件名'], y=info_df['列数'], name='列数', marker_color='#34C759'),
                row=1, col=2
            )
            
            fig_info.add_trace(
                go.Bar(x=info_df['文件名'], y=info_df['缺失值总数'], name='缺失值', marker_color='#FF9500'),
                row=2, col=1
            )
            
            fig_info.add_trace(
                go.Bar(x=info_df['文件名'], y=info_df['内存占用 (MB)'], name='内存', marker_color='#FF3B30'),
                row=2, col=2
            )
            
            fig_info.update_layout(height=600, title_text="文件基本信息对比", showlegend=False)
            st.plotly_chart(fig_info, use_container_width=True)
        
        elif comparison_type == "统计摘要对比":
            st.markdown("**统计摘要对比**")
            
            all_numeric_cols = set()
            for file_name, file_info in st.session_state['comparison_data'].items():
                numeric_cols = file_info['data'].select_dtypes(include=['float64', 'int64']).columns.tolist()
                all_numeric_cols.update(numeric_cols)
            
            if all_numeric_cols:
                selected_col = st.selectbox("选择数值列进行对比", list(all_numeric_cols))
                
                stats_data = []
                for file_name, file_info in st.session_state['comparison_data'].items():
                    data = file_info['data']
                    if selected_col in data.columns:
                        col_data = data[selected_col].dropna()
                        if len(col_data) > 0:
                            stats_data.append({
                                '文件名': file_name,
                                '计数': len(col_data),
                                '平均值': col_data.mean(),
                                '标准差': col_data.std(),
                                '最小值': col_data.min(),
                                '25%': col_data.quantile(0.25),
                                '中位数': col_data.median(),
                                '75%': col_data.quantile(0.75),
                                '最大值': col_data.max()
                            })
                
                if stats_data:
                    stats_df = pd.DataFrame(stats_data)
                    st.dataframe(stats_df, use_container_width=True)
                    
                    st.markdown(f"**{selected_col} 分布对比**")
                    
                    fig_box = go.Figure()
                    
                    for file_name, file_info in st.session_state['comparison_data'].items():
                        data = file_info['data']
                        if selected_col in data.columns:
                            fig_box.add_trace(go.Box(y=data[selected_col].dropna(), name=file_name))
                    
                    fig_box.update_layout(title_text=f'{selected_col} 箱线图对比',
                                         yaxis_title=selected_col)
                    st.plotly_chart(fig_box, use_container_width=True)
                    
                    st.markdown(f"**{selected_col} 统计指标对比**")
                    
                    metrics_to_plot = ['平均值', '中位数', '标准差', '最小值', '最大值']
                    selected_metrics = st.multiselect("选择统计指标", metrics_to_plot, default=['平均值', '中位数'])
                    
                    if selected_metrics:
                        fig_metrics = make_subplots(rows=1, cols=len(selected_metrics),
                                                    subplot_titles=selected_metrics)
                        
                        colors = px.colors.qualitative.Plotly
                        
                        for i, metric in enumerate(selected_metrics):
                            fig_metrics.add_trace(
                                go.Bar(x=stats_df['文件名'], y=stats_df[metric], 
                                      name=metric, marker_color=colors[i % len(colors)]),
                                row=1, col=i+1
                            )
                        
                        fig_metrics.update_layout(height=400, title_text=f"{selected_col} 统计指标对比",
                                                  showlegend=False)
                        st.plotly_chart(fig_metrics, use_container_width=True)
            else:
                st.info("没有找到共同的数值列进行对比")
        
        elif comparison_type == "列结构对比":
            st.markdown("**列结构对比**")
            
            all_columns = set()
            column_info = {}
            
            for file_name, file_info in st.session_state['comparison_data'].items():
                data = file_info['data']
                cols = data.columns.tolist()
                all_columns.update(cols)
                column_info[file_name] = {
                    'columns': cols,
                    'dtypes': {col: str(data[col].dtype) for col in cols}
                }
            
            comparison_matrix = []
            for col in all_columns:
                row = {'列名': col}
                for file_name in st.session_state['comparison_data'].keys():
                    if col in column_info[file_name]['columns']:
                        row[file_name] = column_info[file_name]['dtypes'][col]
                    else:
                        row[file_name] = '❌ 不存在'
                comparison_matrix.append(row)
            
            comparison_df = pd.DataFrame(comparison_matrix)
            st.dataframe(comparison_df, use_container_width=True)
            
            st.markdown("**列存在性统计**")
            col_counts = []
            for col in all_columns:
                count = sum(1 for file_name in st.session_state['comparison_data'].keys() 
                           if col in column_info[file_name]['columns'])
                col_counts.append({
                    '列名': col,
                    '存在文件数': count,
                    '存在比例': f"{count/len(st.session_state['comparison_data'])*100:.0f}%"
                })
            
            col_counts_df = pd.DataFrame(col_counts)
            st.dataframe(col_counts_df, use_container_width=True)
        
        else:
            st.markdown("**自定义对比**")
            
            all_numeric_cols = set()
            for file_name, file_info in st.session_state['comparison_data'].items():
                numeric_cols = file_info['data'].select_dtypes(include=['float64', 'int64']).columns.tolist()
                all_numeric_cols.update(numeric_cols)
            
            all_categorical_cols = set()
            for file_name, file_info in st.session_state['comparison_data'].items():
                cat_cols = file_info['data'].select_dtypes(include=['object']).columns.tolist()
                all_categorical_cols.update(cat_cols)
            
            if all_numeric_cols:
                col1, col2 = st.columns(2)
                
                with col1:
                    x_axis_type = st.radio("X轴类型", ["文件名称", "分类列"])
                
                with col2:
                    y_col = st.selectbox("选择Y轴数值列", list(all_numeric_cols))
                
                agg_func = st.selectbox("聚合函数", ["平均值", "总和", "计数", "中位数"])
                
                agg_map = {"平均值": "mean", "总和": "sum", "计数": "count", "中位数": "median"}
                
                if st.button("生成对比图表"):
                    plot_data = []
                    
                    for file_name, file_info in st.session_state['comparison_data'].items():
                        data = file_info['data']
                        if y_col in data.columns:
                            if x_axis_type == "文件名称":
                                agg_value = data[y_col].agg(agg_map[agg_func])
                                plot_data.append({
                                    '分组': file_name,
                                    '数值': agg_value
                                })
                            else:
                                if all_categorical_cols:
                                    group_col = st.selectbox("选择分组列", list(all_categorical_cols))
                                    if group_col in data.columns:
                                        grouped = data.groupby(group_col)[y_col].agg(agg_map[agg_func]).reset_index()
                                        for _, row in grouped.iterrows():
                                            plot_data.append({
                                                '分组': f"{file_name} - {row[group_col]}",
                                                '数值': row[y_col],
                                                '文件': file_name
                                            })
                    
                    if plot_data:
                        plot_df = pd.DataFrame(plot_data)
                        
                        fig_compare = px.bar(plot_df, x='分组', y='数值',
                                            color='文件' if '文件' in plot_df.columns else None,
                                            title=f'{agg_func} of {y_col} 对比',
                                            text_auto=True)
                        
                        st.plotly_chart(fig_compare, use_container_width=True)
    else:
        st.info("请上传文件以进行数据对比")

def show_instructions():
    st.title("使用说明")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "快速入门", "数据清洗", "数据分析", "可视化", "高级功能"
    ])
    
    with tab1:
        st.markdown("""
        ## 快速入门指南
        
        ### 1. 数据导入
        在**数据概览**页面上传您的 CSV、Excel 或 JSON 文件。
        
        ### 2. 全局筛选
        - 上传数据后，可以使用全局筛选器对数据进行筛选
        - 筛选条件会同步应用到所有图表和分析
        - 点击"应用筛选"按钮生效
        
        ### 3. 基本流程
        1. 数据概览 → 上传和预览数据
        2. 数据清洗 → 处理数据质量问题
        3. 数据分析 → 进行统计分析
        4. 可视化 → 创建图表
        5. 模板管理 → 保存和加载配置
        """)
    
    with tab2:
        st.markdown("""
        ## 数据清洗功能
        
        ### 一键智能清洗
        - **自动删除重复行**: 自动检测并删除重复数据
        - **自动处理缺失值**: 数值列用中位数填充，分类列用众数填充
        - **检测异常值**: 使用IQR法或Z-score法检测潜在异常值
        
        ### 手动清洗选项
        1. **重复值处理**: 删除全部重复行或基于选定列删除
        2. **缺失值处理**: 
           - 删除包含缺失值的行
           - 用平均值、中位数、众数或指定值填充
        3. **异常值处理**:
           - 删除异常值
           - 用边界值替换
           - 用中位数替换
        4. **数据转换**:
           - 删除列、重命名列
           - 数据类型转换
        
        ### 模板保存
        可以将清洗步骤保存为模板，下次直接加载使用。
        """)
    
    with tab3:
        st.markdown("""
        ## 数据分析功能
        
        ### 描述性统计
        - 数值列的基本统计（均值、标准差、偏度、峰度等）
        - 分类列的计数和百分比
        - 分布可视化（直方图+箱线图）
        
        ### 相关性分析
        - 相关系数矩阵
        - P值显著性检验
        - 热力图显示（含显著性标注）
          - `***` p < 0.001 (极显著)
          - `**` p < 0.01 (非常显著)
          - `*` p < 0.05 (显著)
        
        ### 时间序列分析
        - 按日/周/月/季度/年聚合
        - 趋势线计算和方向分析
        - 季节性分解（数据量足够时）
        
        ### 交互式透视表
        - 灵活配置行、列、值
        - 多种聚合函数（求和、平均值、计数等）
        - 支持多种图表可视化
        
        ### 高级统计
        - 单样本T检验
        - 方差分析 (ANOVA)
        """)
    
    with tab4:
        st.markdown("""
        ## 数据可视化功能
        
        ### 基础图表
        - 散点图、线图、柱状图
        - 箱线图、直方图、饼图
        - 热力图、面积图、漏斗图
        
        ### 组合图表
        - **双轴图**: 支持柱状+线图、双柱状、双线图组合
        - 自定义双轴图：自由选择每个轴的图表类型
        
        ### 多子图并排
        - 支持多种布局：1x2、2x1、2x2、1x3、3x1
        - 每个子图可选择不同的图表类型
        
        ### 图表下钻
        - 多层级下钻查看明细数据
        - 支持多级分类层次
        - 可查看最底层明细数据
        
        ### 主题和配色
        - 内置4种主题：现代蓝、深色、暖色调、绿色系
        - 自定义主题：可自定义6种颜色、背景色等
        - 主题可保存为模板
        """)
    
    with tab5:
        st.markdown("""
        ## 高级功能
        
        ### 模板管理
        支持三种类型的模板：
        1. **主题模板**: 保存配色方案
        2. **图表模板**: 保存图表配置
        3. **清洗模板**: 保存数据清洗步骤
        
        ### 多文件数据对比
        - 支持同时上传多个文件
        - Excel文件可选择不同工作表
        - 对比类型：
          - 基本信息对比（行数、列数、缺失值等）
          - 统计摘要对比（均值、中位数、标准差等）
          - 列结构对比（列存在性、数据类型）
          - 自定义对比（灵活配置对比维度）
        
        ### 聚类分析
        - K-Means聚类算法
        - 支持标准化数据
        - 可视化聚类结果
        - 查看聚类中心和统计
        
        ### 高级分组聚合
        - 多列分组
        - 多列聚合
        - 多种聚合函数同时应用
        
        ### 全局筛选联动
        - 在数据概览页面设置全局筛选
        - 筛选条件自动同步到所有图表和分析
        - 支持清除筛选和重置数据
        """)

if __name__ == '__main__':
    main()