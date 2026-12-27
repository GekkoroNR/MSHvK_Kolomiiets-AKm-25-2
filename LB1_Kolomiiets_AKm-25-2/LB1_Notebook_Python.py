import pandas as pd
import matplotlib.pyplot as plt

pokemon = pd.read_csv("data/pokemon.csv")
combats = pd.read_csv("data/combats.csv")
tests = pd.read_csv("data/tests.csv")

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', None)

print("Pokemon:", pokemon.shape)
print("Combats:", combats.shape)
print("Tests:", tests.shape, '\n')

data = pokemon.copy()
print('HEAD\n', data.head(), '\n')
print('TAIL\n', data.tail(), '\n')
print('COLUMNS\n', data.columns, '\n')
print('SHAPE\n', data.shape, '\n')
print('INFO')
data.info()

print('\nTYPE_1\n', data['Type 1'].value_counts(dropna = False), '\n')
print('OUTLIER EXAMPLE\n', (1, 2, 3, 4, 200), '\n')
print('DESCRIBE\n', data.describe(), '\n')

data.boxplot(column = 'Attack', by = 'Legendary')
plt.show()

data_new = data.head()
print('DATA_NEW\n', data_new, '\n')
melted = pd.melt(frame = data_new, id_vars = 'Name', value_vars = ['Attack', 'Defense'])
print('MELTED\n', melted, '\n')
print('UNMELTED\n', melted.pivot(index = 'Name', columns = 'variable', values = 'value'), '\n')

data1 = data.head()
data2 = data.tail()
conc_data_row = pd.concat([data1, data2], axis = 0, ignore_index = True)
print('CONCAT\n', conc_data_row, '\n')

data1 = data['Attack'].head()
data2 = data['Defense'].head()
conc_data_col = pd.concat([data1, data2], axis = 1)
print('CONCAT_COL\n', conc_data_col, '\n')

print('DTYPES BEFORE\n', data.dtypes, '\n')
data['Type 1'] = data['Type 1'].astype('category')
data['Speed'] = data['Speed'].astype('float')
print('DTYPES AFTER\n', data.dtypes, '\n')

print('INFO BEFORE CLEANING')
data.info()
print('\nTYPE_2\n', data['Type 2'].value_counts(dropna = False), '\n')

data1 = data.dropna(subset = ['Type 2']).copy()
print('SHAPE AFTER DROPNA\n', data1.shape, '\n')
assert 1 == 1
assert data1['Type 2'].notnull().all()

data['Type 2'] = data['Type 2'].fillna('empty')
print('MISSING TYPE_2\n', data['Type 2'].isna().sum(), '\n')
assert data['Type 2'].notnull().all()

country = ["Spain", "France"]
population = ["11", "12"]
list_label = ["country", "population"]
list_col = [country, population]
zipped = list(zip(list_label, list_col))
data_dict = dict(zipped)
df = pd.DataFrame(data_dict)
print('DATAFRAME\n', df, '\n')

df["capital"] = ["madrid", "paris"]
print('CAPITAL\n', df, '\n')

df["income"] = 0
print('INCOME\n', df, '\n')

data1 = data.loc[:, ["Attack", "Defense", "Speed"]]
data1.plot()
plt.show()

data1.plot(subplots = True)
plt.show()

data1.plot(kind = "scatter", x = "Attack", y = "Defense")
plt.show()

data1.plot(kind = "hist", y = "Defense", bins = 50, range = (0, 250), density = True)
plt.show()

fig, axes = plt.subplots(nrows = 2, ncols = 1)
data1.plot(kind = "hist", y = "Defense", bins = 50, range = (0, 250), density = True, ax = axes[0])
data1.plot(kind = "hist", y = "Defense", bins = 50, range = (0, 250), density = True, ax = axes[1], cumulative = True)
plt.show()

print('DESCRIBE AFTER CLEANING\n', data.describe(), '\n')

time_list = ["1992-03-08", "1992-04-12"]
print('TYPE BEFORE\n', type(time_list[1]), '\n')
datetime_object = pd.to_datetime(time_list)
print('TYPE AFTER\n', type(datetime_object), '\n')

data2 = data.head().copy()
date_list = ["1992-01-10", "1992-02-10", "1992-03-10", "1993-03-15", "1993-03-16"]
datetime_object = pd.to_datetime(date_list)
data2["date"] = datetime_object
data2 = data2.set_index("date")
print('DATE INDEX\n', data2, '\n')

print('DATE\n', data2.loc["1993-03-16"], '\n')
print('DATE RANGE\n', data2.loc["1992-03-10":"1993-03-16"], '\n')

print('YEAR\n', data2.resample("YE").mean(numeric_only = True), '\n')
print('MONTH\n', data2.resample("ME").mean(numeric_only = True), '\n')

print('FIRST AND INTERPOLATE\n', data2.select_dtypes(include = "number").resample("ME").first().interpolate("linear"), '\n')
print('MEAN AND INTERPOLATE\n', data2.resample("ME").mean(numeric_only = True).interpolate("linear"), '\n')
