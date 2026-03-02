import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#1.ucitavanje podataka i prikaz prvih pet redova i poslednjih(PROBLEM STATEMENT)

pd.set_option('display.max_columns',20)
pd.set_option('display.width', None)
data=pd.read_csv('dataset.csv')
print(data.head(5))
print()
print(data.tail(5))

#2.prikaz konciznih informacija o sadrzaju tabele i deskriptivne statistike o svim atributima(DATA ANALYSIS)

print(data.info()) # data profiling
print(data.describe()) #feature statistics
print(data.describe(include=['object', 'str']))

#Vidimo da teacher_quality,parental_education_level i distance_from_home nemaju sve not null vrednosti
#Vidimo da su redom medium,high_school i near najfrekventijnij podaci za te kolone pa to mozemo da uzmemp

#3.Analiza nedostajucih vrednosti i njihova obrada(DATA CLEANSING)
data.Parental_Education_Level=data.Parental_Education_Level.fillna("High School")
print(data.loc[data.Parental_Education_Level.isnull()].head())
data.Teacher_Quality=data.Teacher_Quality.fillna("Medium")
print(data.loc[data.Teacher_Quality.isnull()].head())
data.Distance_from_Home=data.Distance_from_Home.fillna("Near")
print(data.loc[data.Distance_from_Home.isnull()].head())
print(data.info())
print(data.head(5))


#4.Graficki prikaz zavisnost izlaznog atributa od numerickih atrbita(scatter), kao i od kategorih atirbuta (boxplot i bar plot)

numeric_atributes=['Hours_Studied','Attendance','Sleep_Hours','Previous_Scores','Tutoring_Sessions']

categoric_atributes=['Parental_Involvement','Access_to_Resources','Extracurricular_Activities',
                     'Motivation_Level','Internet_Access','Family_Income','Teacher_Quality',
                     'School_Type','Peer_Influence','Physical_Activity','Learning_Disabilities',
                     'Parental_Education_Level','Distance_from_Home','Gender']

for num_atribute in numeric_atributes:
    plt.scatter(data[num_atribute], data['Exam_Score'], alpha=0.5, s=10)
    plt.xlabel(num_atribute)
    plt.ylabel('Exam_Score')
    plt.title(f'Exam_Score vs {num_atribute}')
    plt.show(block=False)

for cat_atribute in categoric_atributes:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=cat_atribute, y='Exam_Score', data=data)
    plt.title(f'Exam_Score vs {cat_atribute}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Bar plot
for cat_atribute in categoric_atributes:
    plt.figure(figsize=(8, 4))
    sns.barplot(x=cat_atribute, y='Exam_Score', data=data)
    plt.title(f'Prosečan Exam_Score vs {cat_atribute}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

plt.plot(x='Parental_Involvemennt', y='Exam_Score', data=data)

#5.Enkodovanje kategorickih atributa po potrebi
#Bonus FEATURE ENGINEERING

data_train=data[['Hours_Studied','Attendance','Parental_Involvement','Access_to_Resources','Extracurricular_Activities',
                      'Sleep_Hours','Previous_Scores','Motivation_Level','Internet_Access','Tutoring_Sessions',
                      'Family_Income','Teacher_Quality','School_Type','Peer_Influence','Physical_Activity',
                      'Learning_Disabilities','Parental_Education_Level','Distance_from_Home','Gender','Exam_Score']]

#labels=data.loc[:'Exam_Score']

#treba da se enkoduje Parental_Involvment,Acces_To_Resources,ExtraCuricular_Actiivies,Motivation_Level,
# Family_Income,Teacher_quality,School_Type,Peer_Influence,Physicial_Actiivty,Learning_Disavilities,Parenal_education_level,Distance_from_Home,Gender

le=LabelEncoder()
data_train.Gender=le.fit_transform(data_train.Gender)

#print(data_train.head())

ohe=OneHotEncoder(dtype=int,sparse_output=False)

#kategoricki atirbuti

#Pareanl Involvment
Parental_Involvement=ohe.fit_transform(data_train.Parental_Involvement.to_numpy().reshape(-1,1))
data_train.drop(columns=['Parental_Involvement'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Parental_Involvement,columns=ohe.get_feature_names_out(['Parental_Involvement'])))
#Acces to Resocuers
Access_to_Resources=ohe.fit_transform(data_train.Access_to_Resources.to_numpy().reshape(-1,1))
data_train.drop(columns=['Access_to_Resources'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Access_to_Resources,columns=ohe.get_feature_names_out(['Access_to_Resources'])))
#Extracuriccular
Extracurricular_Activities=ohe.fit_transform(data_train.Extracurricular_Activities.to_numpy().reshape(-1,1))
data_train.drop(columns=['Extracurricular_Activities'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Extracurricular_Activities,columns=ohe.get_feature_names_out(['Extracurricular_Activities'])))
#Motivation_level
Motivation_Level=ohe.fit_transform(data_train.Motivation_Level.to_numpy().reshape(-1,1))
data_train.drop(columns=['Motivation_Level'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Motivation_Level,columns=ohe.get_feature_names_out(['Motivation_Level'])))
#Family Income
Family_Income=ohe.fit_transform(data_train.Family_Income.to_numpy().reshape(-1,1))
data_train.drop(columns=['Family_Income'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Family_Income,columns=ohe.get_feature_names_out(['Family_Income'])))
#School Type
School_Type=ohe.fit_transform(data_train.School_Type.to_numpy().reshape(-1,1))
data_train.drop(columns=['School_Type'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=School_Type,columns=ohe.get_feature_names_out(['School_Type'])))
#Teacher_quality
Teacher_Quality=ohe.fit_transform(data_train.Teacher_Quality.to_numpy().reshape(-1,1))
data_train.drop(columns=['Teacher_Quality'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Teacher_Quality,columns=ohe.get_feature_names_out(['Teacher_Quality'])))
#Peer_Influence
Peer_Influence=ohe.fit_transform(data_train.Peer_Influence.to_numpy().reshape(-1,1))
data_train.drop(columns=['Peer_Influence'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Peer_Influence,columns=ohe.get_feature_names_out(['Peer_Influence'])))
#Leaning_disabilites
Learning_Disabilities=ohe.fit_transform(data_train.Learning_Disabilities.to_numpy().reshape(-1,1))
data_train.drop(columns=['Learning_Disabilities'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Learning_Disabilities,columns=ohe.get_feature_names_out(['Learning_Disabilities'])))
#Parental edu
Parental_Education_Level=ohe.fit_transform(data_train.Parental_Education_Level.to_numpy().reshape(-1,1))
data_train.drop(columns=['Parental_Education_Level'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Parental_Education_Level,columns=ohe.get_feature_names_out(['Parental_Education_Level'])))
#distanc eform home
Distance_from_Home=ohe.fit_transform(data_train.Distance_from_Home.to_numpy().reshape(-1,1))
data_train.drop(columns=['Distance_from_Home'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Distance_from_Home,columns=ohe.get_feature_names_out(['Distance_from_Home'])))
#gender
Gender=ohe.fit_transform(data_train.Gender.to_numpy().reshape(-1,1))
data_train.drop(columns=['Gender'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Gender,columns=ohe.get_feature_names_out(['Gender'])))
#Physical acitivit
Physical_Activity=ohe.fit_transform(data_train.Physical_Activity.to_numpy().reshape(-1,1))
data_train.drop(columns=['Physical_Activity'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Physical_Activity,columns=ohe.get_feature_names_out(['Physical_Activity'])))
#Internet_Access
Internet_Access=ohe.fit_transform(data_train.Internet_Access.to_numpy().reshape(-1,1))
data_train.drop(columns=['Internet_Access'],inplace=True)
data_train=data_train.join(pd.DataFrame(data=Internet_Access,columns=ohe.get_feature_names_out(['Internet_Access'])))


print(data_train.head())

#6.Standardizacija numerickih atributa po potrebi

numeric_atributes=['Hours_Studied','Attendance','Sleep_Hours','Previous_Scores','Tutoring_Sessions']
scaler=MinMaxScaler()
for num_atb in numeric_atributes:
    data_train[[num_atb]]=scaler.fit_transform(data_train[[num_atb]])

print(data_train.head())

#7.Odabir atributa na test i trening skup

#not useful data:
#useful data: sve je useful
features=['Hours_Studied','Attendance','Parental_Involvement','Access_to_Resources','Extracurricular_Activities',
                      'Sleep_Hours','Previous_Scores','Motivation_Level','Internet_Access','Tutoring_Sessions',
                      'Family_Income','Teacher_Quality','School_Type','Peer_Influence','Physical_Activity',
                      'Learning_Disabilities','Parental_Education_Level','Distance_from_Home','Gender']

#8.Realizacija modela linearno regresije i knn modeal korsite neki od ugradjenih modeal

#Test/Train Podaci

X = data_train.drop(columns=['Exam_Score'])
y = data_train['Exam_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=234,shuffle=True)

#LinearRegression

lr_model=LinearRegression()
lr_model.fit(X_train,y_train)
lr_predicted=lr_model.predict(X_test)

#KNN algoritam

knn_model=KNeighborsRegressor(n_neighbors=83)
knn_model.fit(X_train,y_train)
knn_predicted=knn_model.predict(X_test)

#9.Prikaz svih dobijenih parametara modeal i vresntoi greske(MAE,MSE)
ser_pred=pd.Series(data=lr_predicted,name='Prediceted_LinearRegression',index=X_test.index)
res_data=pd.concat([X_test,y_test,ser_pred],axis=1)
print(res_data.head(10))

ser_pred1=pd.Series(data=knn_predicted,name='Prediceted_KNN',index=X_test.index)
res_data1=pd.concat([X_test,y_test,ser_pred1],axis=1)
print(res_data1.head(10))

print(f"Linear regression MAE: {mean_absolute_error(y_test, lr_predicted):.2f}")
print(f"Linear regression MSE: {mean_squared_error(y_test, lr_predicted):.2f}")

print(f"Knn MAE: {mean_absolute_error(y_test, knn_predicted):.2f}")
print(f"Knn MSE: {mean_squared_error(y_test, knn_predicted):.2f}")

print(f"Coef: {lr_model.coef_}")

#10.Uporedjivanje dobijenih reuzltata

results = pd.DataFrame({
    'Model': ['Linear Regression', 'KNN'],
    'MAE': [mean_absolute_error(y_test, lr_predicted), mean_absolute_error(y_test, knn_predicted)],
    'MSE': [mean_squared_error(y_test, lr_predicted), mean_squared_error(y_test, knn_predicted)],
    'R2': [r2_score(y_test, lr_predicted), r2_score(y_test, knn_predicted)]
})
print(results)
