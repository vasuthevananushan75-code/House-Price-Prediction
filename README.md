

\# 🏠 AI House Price Prediction System



\## Project Overview



The AI House Price Prediction System is a Machine Learning project developed using Python.



It predicts house prices based on different property features using Regression algorithms.



The project includes data analysis, visualization, model training, model comparison, feature importance analysis and a graphical user interface.



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- Joblib

\- Tkinter



\## Machine Learning Algorithms



1\. Linear Regression

2\. Decision Tree Regressor

3\. Random Forest Regressor



\## Dataset



California Housing Dataset



Dataset contains 20,640 records and 8 input features.



\### Input Features



\- Median Income

\- House Age

\- Average Rooms

\- Average Bedrooms

\- Population

\- Average Occupancy

\- Latitude

\- Longitude



\### Target Variable



MedHouseVal



\## Model Performance



| Algorithm | MAE | RMSE | R2 Score |

|---|---:|---:|---:|

| Linear Regression | 0.5332 | 0.7456 | 0.5758 |

| Decision Tree | 0.4542 | 0.7030 | 0.6228 |

| Random Forest | 0.3277 | 0.5060 | 0.8046 |



Best Model: Random Forest Regressor



\## Project Structure



```text

House\_Price\_Prediction/

│

├── dataset/

├── data\_analysis.py

├── train\_model.py

├── compare\_models.py

├── feature\_importance.py

├── predict.py

├── gui.py

├── requirements.txt

├── README.md

└── .gitignore

```



\## Installation



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

```



Move into the project folder:



```bash

cd House\_Price\_Prediction

```



Create virtual environment:



```bash

python -m venv venv

```



Activate environment:



```bash

venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Run the Project



Download and analyze dataset:



```bash

python data\_analysis.py

```



Train the models:



```bash

python train\_model.py

```



Compare machine learning algorithms:



```bash

python compare\_models.py

```



Analyze feature importance:



```bash

python feature\_importance.py

```



Launch desktop application:



```bash

python gui.py

```



Note: The trained model file must be generated before launching the GUI. The model files are excluded from Git and should be generated locally using the training scripts.



\## GUI Features



\- User-friendly desktop interface

\- Eight property input fields

\- Random Forest prediction

\- Input validation

\- Prediction result display

\- Clear input functionality



\## Project Objective



To develop an intelligent house price prediction system using Machine Learning techniques and provide an easy-to-use desktop application.



\## Author



AI House Price Prediction Project



\## License



Educational Project



