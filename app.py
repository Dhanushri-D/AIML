import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# LOAD MODEL AND DATA
# -----------------------------
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="💻 Laptop Price Predictor",
    page_icon="💰",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS (Apple Glassmorphism with Side Panels)
# -----------------------------
st.markdown("""
<style>
/* Background Gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(120deg, #e0eafc, #cfdef3);
    color: #000000;
    font-family: 'SF Pro Display', 'Helvetica Neue', sans-serif;
}

/* Title */
h1 {
    text-align: center;
    font-weight: 700;
    background: linear-gradient(90deg, #1e3c72, #2a5298);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.5rem;
    margin-bottom: 0.2rem;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 1.05rem;
    color: #333333aa;
    margin-bottom: 1.5rem;
}

/* Glass Card Container */
.main-card {
    background: rgba(255, 255, 255, 0.55);
    border-radius: 20px;
    padding: 30px 50px;
    backdrop-filter: blur(18px);
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
}

/* Input Styling */
div[data-baseweb="select"], input, .stNumberInput, .stSlider {
    background: rgba(255,255,255,0.7) !important;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.4);
    color: #000;
    font-weight: 500;
}

/* Button Styling */
.stButton>button {
    background: linear-gradient(90deg, #007aff, #00c6ff);
    color: white;
    border-radius: 12px;
    padding: 10px 25px;
    border: none;
    font-weight: 600;
    box-shadow: 0 4px 10px rgba(0,0,0,0.2);
    transition: all 0.3s ease-in-out;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(0,0,0,0.25);
}

/* Result Card */
.result-box {
    background: rgba(255,255,255,0.4);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
.result-box h2 {
    color: #1e3c72;
    font-weight: 700;
}

/* Left / Right panels */
.side-panel {
    background: rgba(255,255,255,0.35);
    border-radius: 20px;
    backdrop-filter: blur(20px);
    box-shadow: 0 4px 25px rgba(0,0,0,0.05);
    padding: 25px;
    text-align: center;
    color: #333;
    height: 100%;
}

/* Emojis inside panels */
.side-panel h3 {
    color: #1e3c72;
}

/* Footer */
.footer {
    text-align: center;
    color: #444;
    margin-top: 3rem;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown("<h1>💻 Laptop Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict laptop prices with precision — crafted in an elegant glassmorphic UI inspired by Apple.</p>", unsafe_allow_html=True)

# -----------------------------
# LAYOUT
# -----------------------------
left_col, mid_col, right_col = st.columns([1, 2, 1])

# Left info panel
with left_col:
    st.markdown("<div class='side-panel'><h3>💡 Tips</h3>"
                "<p>Use realistic configurations for accurate predictions.</p>"
                "<p>Try changing RAM, CPU, or Screen Size to see how the price shifts.</p>"
                "<p>This AI model uses trained data and intelligent regression.</p></div>",
                unsafe_allow_html=True)

# Main predictor card
with mid_col:
    st.markdown("<div class='main-card'>", unsafe_allow_html=True)

    company = st.selectbox('Brand', df['Company'].unique())
    type_ = st.selectbox('Type', df['TypeName'].unique())
    ram = st.selectbox('RAM (in GB)', [2,4,6,8,12,16,24,32,64])
    weight = st.number_input('Weight of the Laptop (kg)')
    touchscreen = st.selectbox('Touchscreen', ['No','Yes'])
    ips = st.selectbox('IPS Display', ['No','Yes'])
    screen_size = st.slider('Screen Size (in inches)', 10.0, 18.0, 13.0)
    resolution = st.selectbox('Screen Resolution', [
        '1920x1080','1366x768','1600x900','3840x2160',
        '3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'
    ])
    cpu = st.selectbox('CPU', df['Cpu brand'].unique())
    hdd = st.selectbox('HDD (in GB)', [0,128,256,512,1024,2048])
    ssd = st.selectbox('SSD (in GB)', [0,8,128,256,512,1024])
    gpu = st.selectbox('GPU', df['Gpu brand'].unique())
    os = st.selectbox('Operating System', df['os'].unique())

    if st.button('🔮 Predict Price'):
        touchscreen = 1 if touchscreen == 'Yes' else 0
        ips = 1 if ips == 'Yes' else 0
        X_res, Y_res = map(int, resolution.split('x'))
        ppi = ((X_res**2 + Y_res**2) ** 0.5) / screen_size

        query_df = pd.DataFrame({
            'Company': [company],
            'TypeName': [type_],
            'Ram': [ram],
            'Weight': [weight],
            'Touchscreen': [touchscreen],
            'Ips': [ips],
            'ppi': [ppi],
            'Cpu brand': [cpu],
            'HDD': [hdd],
            'SSD': [ssd],
            'Gpu brand': [gpu],
            'os': [os]
        })

        try:
            prediction = pipe.predict(query_df)[0]
            price = int(np.exp(prediction))
            st.markdown(f"<div class='result-box'><h2>💰 Estimated Price: ₹{price}</h2></div>", unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

# Right info panel
with right_col:
    st.markdown("<div class='side-panel'><h3>⚙️ About</h3>"
                "<p>This model was trained using regression on laptop specs data.</p>"
                "<p>It captures key hardware parameters to estimate prices realistically.</p>"
                "<p>Built with ❤️ using Streamlit and Scikit-learn.</p></div>",
                unsafe_allow_html=True)



# import streamlit as st
# import pickle
# import numpy as np

# # import the model
# pipe = pickle.load(open('pipe.pkl','rb'))
# df = pickle.load(open('df.pkl','rb'))

# st.title("Laptop Predictor")

# # brand
# company = st.selectbox('Brand',df['Company'].unique())

# # type of laptop
# type = st.selectbox('Type',df['TypeName'].unique())

# # Ram
# ram = st.selectbox('RAM(in GB)',[2,4,6,8,12,16,24,32,64])

# # weight
# weight = st.number_input('Weight of the Laptop')

# # Touchscreen
# touchscreen = st.selectbox('Touchscreen',['No','Yes'])

# # IPS
# ips = st.selectbox('IPS',['No','Yes'])

# # screen size
# screen_size = st.slider('Scrensize in inches', 10.0, 18.0, 13.0)

# # resolution
# resolution = st.selectbox('Screen Resolution',['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])

# #cpu
# cpu = st.selectbox('CPU',df['Cpu brand'].unique())

# hdd = st.selectbox('HDD(in GB)',[0,128,256,512,1024,2048])

# ssd = st.selectbox('SSD(in GB)',[0,8,128,256,512,1024])

# gpu = st.selectbox('GPU',df['Gpu brand'].unique())

# os = st.selectbox('OS',df['os'].unique())

# if st.button('Predict Price'):
#     # Convert categorical Yes/No
#     touchscreen = 1 if touchscreen == 'Yes' else 0
#     ips = 1 if ips == 'Yes' else 0

#     # Compute PPI
#     X_res, Y_res = map(int, resolution.split('x'))
#     ppi = ((X_res**2 + Y_res**2) ** 0.5) / screen_size

#     # Query as DataFrame (not np.array)
#     import pandas as pd
#     query_df = pd.DataFrame({
#         'Company': [company],
#         'TypeName': [type],
#         'Ram': [ram],
#         'Weight': [weight],
#         'Touchscreen': [touchscreen],
#         'Ips': [ips],
#         'ppi': [ppi],
#         'Cpu brand': [cpu],
#         'HDD': [hdd],
#         'SSD': [ssd],
#         'Gpu brand': [gpu],
#         'os': [os]
#     })

#     # Predict
#     try:
#         prediction = pipe.predict(query_df)[0]
#         price = int(np.exp(prediction))
#         st.success(f"The predicted price of this configuration is ₹{price}")
#     except Exception as e:
#         st.error(f"Prediction failed: {e}")
# if st.button('Predict Price'):
#     # query
#     ppi = None
#     if touchscreen == 'Yes':
#         touchscreen = 1
#     else:
#         touchscreen = 0

#     if ips == 'Yes':
#         ips = 1
#     else:
#         ips = 0

#     X_res = int(resolution.split('x')[0])
#     Y_res = int(resolution.split('x')[1])
#     ppi = ((X_res**2) + (Y_res**2))**0.5/screen_size
#     query = np.array([company,type,ram,weight,touchscreen,ips,ppi,cpu,hdd,ssd,gpu,os])

#     query = query.reshape(1,12)
#     st.title("The predicted price of this configuration is " + str(int(np.exp(pipe.predict(query)[0]))))
