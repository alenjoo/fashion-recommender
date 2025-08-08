# 👗 Fashion Recommendation System  
**A deep learning-powered system that suggests visually similar fashion items using ResNet-50 and KNN.**  

[![Streamlit](https://img.shields.io/badge/Deployed%20on-Streamlit-FF4B4B?logo=streamlit)](https://your-streamlit-app-link.com)  
[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)  
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)  





## Getting the data for processing

The images from Kaggle Fashion Product Images Dataset. The 
inventory is then run through the neural networks to classify and generate embeddings and the output 
is then used to generate recommendations. 


## Experiment and results

The concept of Transfer learning is used to overcome the issues of the small size Fashion dataset. 
Therefore we pre-train the classification models on the DeepFashion dataset that consists of 44,441
garment images. The networks are trained and validated on the dataset taken. 




## Dataset Link

 - [Kaggle Dataset Big size 15 GB](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)

 - [Kaggle Dataset Small size 572 MB](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)






 Installation

Use pip to install the requirements.

~~~bash
pip install -r requirements.txt
~~~




## 📖Usage

To run the web server, simply execute streamlit with the main recommender app:

```bash
streamlit run main.py
```




## 🛠️ Built With

### Core Dependencies
| Library | Purpose | Version |
|---------|---------|---------|
| [TensorFlow](https://www.tensorflow.org/) | Deep learning framework for ResNet-50 implementation | ≥2.6.0 |
| [scikit-learn](https://scikit-learn.org/) | KNN algorithm for similarity matching | ≥1.0.0 |
| [Streamlit](https://streamlit.io/) | Web application frontend | ≥1.0.0 |

### Computer Vision
- [OpenCV](https://opencv.org/) - Real-time computer vision processing (`opencv-python`)
- [Pillow](https://python-pillow.org/) - Image loading and preprocessing

### Utilities
- [pandas](https://pandas.pydata.org/) - Data manipulation and analysis
- [tqdm](https://tqdm.github.io/) - Progress bars for processing visualization
- [NumPy](https://numpy.org/) - Numerical operations on feature vectors

### Data Handling
- [Pickle](https://docs.python.org/3/library/pickle.html) - Serialization of embeddings and filenames
- [Matplotlib](https://matplotlib.org/) - Optional visualization of results





