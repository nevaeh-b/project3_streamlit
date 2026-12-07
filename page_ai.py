"""AI tab (same content as the Shiny app, plus the Streamlit-specific disclosure)."""
import pandas as pd
import streamlit as st

from common import html_table

st.header("AI")
st.markdown("#### Ethics statement")
st.write("We understand the rules on data and AI use for this project, including following the license and privacy rules "
         "of every dataset we used, understanding all of our code, and knowing that presenting AI output as our own work may be "
         "academic misconduct. We certify that we have followed all of them. Any violation is our responsibility, "
         "and we agree to receive an F in this course if we have not.")
st.write("Signed: 임서원, 조윤서, 유나안, 박채빈, 정예은")

st.markdown("#### What AI did and what we did")
st.markdown("**R Shiny app**")
html_table(pd.DataFrame({
    "Tab": ["PCA", "Data 1", "Data 2"],
    "What AI did": ["PCA 탭 코드 초안 작성과 수정, 시각화 구현 방법과 배포 오류 해결 방법을 알려줌",
                    "직접 표준화, Spearman 등의 분석 설명, Rshiny 코드 작성을 도와줌",
                    "구현 전 시각화 예시를 보여줌, 매개변수나 몰랐던 함수 코드들을 알려줌, Rshiny와 Streamlit 작성 코드들을 알려줌"],
    "What we did": ["P2의 부족한 점을 찾아 신발 디자인 중심 구성, 섹션 구성, 설명 방식과 같은 탭 방향 설정, 실행하며 오류를 찾고 결과가 개념적으로 맞는지 검토",
                    "P2 결과 바탕으로 분석 방향 설정, 이상치 및 그 원인 탐색, 분석 결과 해석하고 앱 구성",
                    "전처리 전 실제로 코드 치면서 데이터셋 확인 및 전처리 방향 잡기, 분석 범위와 비교할 업종 선택, 시각화 된 것을 보고 어느 부분에서 문제가 있었는지 찾고 수정"]}))

st.markdown("**Python Streamlit app (this app)**")
html_table(pd.DataFrame({
    "Tab": ["PCA", "Data 1", "Data 2", "All tabs"],
    "What AI did": [
        "Claude가 R Shiny PCA 탭을 Python으로 옮김: 저장된 PCA 결과(.rds)를 numpy 파일로 변환, 점수·복원·거리 계산과 화면을 Streamlit으로 다시 작성",
        "Claude가 직접 표준화, quasi-Poisson 회귀, F 검정, Spearman, leave-one-out 계산을 statsmodels/scipy로 옮기고 R 결과와 숫자를 대조",
        "Claude가 TF-IDF 탐색, 전처리 비교, 업종 비교(히트맵, 순위, 보고서 읽기)를 Python으로 옮기고 R 결과와 숫자를 대조",
        "그래프를 plotly로 바꾸고, 캐시(st.cache_resource)와 fragment로 계산 효율을 높임"],
    "What we did": ["P2의 부족한 점을 찾아 신발 디자인 중심 구성, 섹션 구성, 설명 방식과 같은 탭 방향 설정, 실행하며 오류를 찾고 결과가 개념적으로 맞는지 검토", "P2 결과 바탕으로 분석 방향 설정, 이상치 및 그 원인 탐색, 분석 결과 해석하고 앱 구성", "전처리 전 실제로 코드 치면서 데이터셋 확인 및 전처리 방향 잡기, 분석 범위와 비교할 업종 선택, 시각화 된 것을 보고 어느 부분에서 문제가 있었는지 찾고 수정"]}))

st.markdown("#### Reflection")
html_table(pd.DataFrame({
    "Member": ["박채빈", "유나안", "임서원", "정예은", "조윤서"],
    "Reflection": [
        "AI가 직접 구현하기 전에 여러 버전의 시각화를 만들어주어 직접 하지 않고 비교할 수 있어서 좋았다. 다만 '부딪힘'과 같은 표현을 빠뜨리기도 하였고 예시로 보여준 시각화에 엉뚱한 설명을 덧붙이거나 다른 숫자를 넣기도 했다. 이를 통해 겉으로 봤을 때 깔끔한 그래프도 틀릴 수 있으며 기존 데이터와 대조해보고 직접 이해하는 것이 중요하다는 것을 깨달았다.",
        "PCA 탭의 코드 초안 작성과 수정은 AI를 활용했고, 신발 디자인 중심 구성, 섹션 구성, 설명 방식 등의 탭의 방향은 스스로 정하고 피드백을 주며 다듬었다. AI가 만든 코드는 직접 실행해 오류를 찾고 결과가 개념적으로 맞는지 검토했으며 스스로 설명할 수 있도록 코드를 단순화해 공부했다.",
        "처음 본 알고리즘인 Spearman도 AI 덕분에 바로 코드로 실행해 볼 수 있었고, 오류 같은 문제도 잘 찾아 주어 활용도가 높았다. 처음에는 Spearman이 낯설어 결과의 타당성을 스스로 판단하기 어려웠다. 이 과정에서 명령을 내리는 사람이 개념을 이해하고 있어야 결과가 잘 나올 수 있음을 확인했고, 결국 AI는 이해를 대신해 주는 도구가 아니라 이해한 사람의 실행을 돕는 도구라는 것을 깨달았다.",
        "시각화한 그래프를 개선하기 위한 방법을 추천받았다. Data1의 분석 방향을 정하고 코드를 작성하는 데 도움을 많이 받았는데, 확실히 시간이 단축되었다. 하지만 이전 분석의 맥락을 이해하지 못하거나, 결과를 과대해석하는 경우가 많았어서 실제 결과와 비교하며 수정하였다. AI는 편리하지만, 결국 자기가 내용을 잘 이해하고, 필요한 부분에서만 쓰는 게 가장 좋다고 생각했다.",
        "AI의 도움으로 몰랐던 코드를 작성할 수 있었다. 하지만 시각화 과정에서 의도와 다르게 코드를 작성해 준 경우가 있었고(예시: 1개 문서에만 나오는 형태소에 대한 눈금을 그리는데 눈금 최댓값을 1으로 하는 바람에 오히려 엄청 많은 문서에 나오는 거처럼 오해받을 시각화 그림이 나옴), 앱을 실행할 때마다 300만 개가 넘는 문서 쌍을 시각화하도록 코드를 짜준 경우도 있었다. 또한 분석 결과를 실제 결과와 다르게 표시하는 일도 종종 있었다. 이를 통해 AI는 몰랐던 코드나 개념을 채우는 데 유용하지만, 그대로 받아들이면 잘못된 결과로 이어질 수 있다는 것을 알게 되었다. 따라서 AI의 결과를 그대로 믿기보다 직접 확인하고 대조하는 과정이 반드시 필요하다고 느꼈다."]}))

st.markdown("#### Contribution")
html_table(pd.DataFrame({
    "Member": ["박채빈", "유나안", "임서원", "정예은", "조윤서"],
    "Contribution": ["Data2 Industry Comparison 탭 구현", "PCA 탭 구현", "Data1 탭 구현 (규모/업종 회귀 모형 비교)",
                     "Data1 탭 구현 (직접표준화, 이상치 탐색 및 민감도 분석)", "Data2 전처리 및 Data2 (Data Overview, Preprocessing) 탭 구현"]}))
