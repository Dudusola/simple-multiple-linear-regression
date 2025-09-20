import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

url = 'FuelConsumptionCo2.csv'

data = pd.read_csv(url)
#To confirm the upload
print(data.sample(5))
#statistical description of data
print(data.describe())
#drop the unwanted data variable
data = data.drop(['MODELYEAR', 'MAKE', 'MODEL', 'VEHICLECLASS', 'TRANSMISSION', 'FUELTYPE'], axis=1)

print(data.corr())

data = data.drop(['CYLINDERS','FUELCONSUMPTION_CITY','FUELCONSUMPTION_HWY', 'FUELCONSUMPTION_COMB'], axis=1)
print(data.head(5))

#plotting the scatter matrix of the data
axes = pd.plotting.scatter_matrix(data, alpha=0.2)
# need to rotate axis labels so we can read them
for ax in axes.flatten():
    ax.xaxis.label.set_rotation(90)
    ax.yaxis.label.set_rotation(0)
    ax.yaxis.label.set_ha('right')
plt.tight_layout()
plt.gcf().subplots_adjust(wspace=0, hspace=0)
plt.show()


X = data.iloc[:, [0,1]].to_numpy()
y = data.iloc[:, 2].to_numpy()

from sklearn import preprocessing

std_scaler = preprocessing.StandardScaler()
X_std = std_scaler.fit_transform(X)

print(pd.DataFrame(X_std).describe().round(2))#check if the data is standardized

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_std, y, test_size=0.2, random_state=42)

from sklearn import linear_model
regression = linear_model.LinearRegression()
regression.fit(X_train, y_train)
coef_ = regression.coef_
intercept_ = regression.intercept_
print('Coefficients:', coef_)
print('Intercept:', intercept_)

#visualize the model
plt.scatter(X_train[:, 0], y_train, color='blue')
plt.plot(X_train[:, 0], coef_[0] * X_train[:, 0] + intercept_, color='red')
plt.xlabel("Engine Size")
plt.ylabel("CO2 Emissions")
plt.savefig("regression_plot1.png") #save the plot as a PNG file
plt.show()

plt.scatter(X_train[:,1], y_train, color='blue')
plt.plot(X_train[:, 1], coef_[1] * X_train[:, 1] + intercept_, color='red')
plt.xlabel('Fuel_CONSUMPTION_COMB_MPG')
plt.ylabel("CO2 Emissions")
plt.savefig("regression_plot2.png") #save the plot as a PNG file
plt.show()

