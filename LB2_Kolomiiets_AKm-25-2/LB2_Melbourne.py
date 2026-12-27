import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv('melburn_data.csv')
features = ['Rooms', 'Bathroom', 'Landsize', 'BuildingArea',
            'YearBuilt', 'Lattitude', 'Longtitude']

print(data.shape)
print(data.head().to_string())
print(data[features + ['Price']].describe().round(2).to_string())
print(data.isna().sum())

data = data.dropna(subset=features + ['Price'])
x = data[features]
y = data['Price']
print('Залишилось рядків', len(data), '\n')

plt.figure()
plt.hist(y / 1000000, bins=40, edgecolor='white')
plt.title('Розподіл цін на житло')
plt.xlabel('Ціна, млн AUD')
plt.ylabel('Кількість помешкань')
plt.show()

x_all, x_test, y_all, y_test = train_test_split(x, y, test_size=0.2, random_state=1)
x_train, x_valid, y_train, y_valid = train_test_split(x_all, y_all, test_size=0.25, random_state=1)
print('Навчання, валідація, тест', len(x_train), len(x_valid), len(x_test), '\n')

median = y_train.median()
median_error = mean_absolute_error(y_valid, [median] * len(y_valid))
print('Медіана', median)
print('MAE медіани', round(median_error, 2), '\n')

tree = DecisionTreeRegressor(random_state=1)
tree.fit(x_train, y_train)
print('Реальні ціни', y_train.head().tolist(), '\n')
print('Прогнози дерева', tree.predict(x_train.head()), '\n')

train_error = mean_absolute_error(y_train, tree.predict(x_train))
tree_error = mean_absolute_error(y_valid, tree.predict(x_valid))
print('MAE дерева на навчанні', round(train_error, 2), '\n')
print('MAE дерева на валідації', round(tree_error, 2), '\n')

leaves = [5, 25, 50, 100, 250, 500, 1000, 5000]
train_errors = []
valid_errors = []

for count in leaves:
    model = DecisionTreeRegressor(max_leaf_nodes=count, random_state=1)
    model.fit(x_train, y_train)
    train_errors.append(mean_absolute_error(y_train, model.predict(x_train)))
    valid_errors.append(mean_absolute_error(y_valid, model.predict(x_valid)))
    print(count, round(train_errors[-1], 2), round(valid_errors[-1], 2))

best_error = min(valid_errors)
best_count = leaves[valid_errors.index(best_error)]
print('Найкраще обмеження листків', best_count, '\n')

plt.figure()
plt.plot(leaves, train_errors, 'o-', label='Навчання')
plt.plot(leaves, valid_errors, 'o-', label='Валідація')
plt.xscale('log')
plt.title('Складність дерева та похибка')
plt.xlabel('Максимальна кількість листків')
plt.ylabel('MAE, AUD')
plt.legend()
plt.show()

forest = RandomForestRegressor(n_estimators=100, random_state=1)
forest.fit(x_train, y_train)
forest_error = mean_absolute_error(y_valid, forest.predict(x_valid))
print('MAE лісу на валідації', round(forest_error, 2), '\n')

names = ['Медіана', 'Дерево', 'Дерево з лімітом', 'Ліс']
errors = [median_error, tree_error, best_error, forest_error]
plt.figure()
plt.barh(names, errors)
plt.title('Порівняння на валідації')
plt.xlabel('MAE, AUD')
plt.tight_layout()
plt.show()

if forest_error <= min(tree_error, best_error):
    final_model = forest
elif best_error <= tree_error:
    final_model = DecisionTreeRegressor(max_leaf_nodes=best_count, random_state=1)
else:
    final_model = tree

print('Обрана модель', final_model)
final_model.fit(x_all, y_all)
prediction = final_model.predict(x_test)

print('MAE тесту', round(mean_absolute_error(y_test, prediction), 2))
print('RMSE тесту', round(mean_squared_error(y_test, prediction) ** 0.5, 2))
print('R2 тесту', round(r2_score(y_test, prediction), 4), '\n')

result = pd.DataFrame({'Факт': y_test, 'Прогноз': prediction})
result['Похибка'] = abs(result['Факт'] - result['Прогноз'])
print(result.head(10).round(2))
print(x_test.iloc[0])

submission = pd.DataFrame({'Id': x_test.index, 'Price': prediction.round(2)})
submission.to_csv('submission_melbourne.csv', index=False)

limit = max(y_test.max(), prediction.max()) / 1000000
plt.figure()
plt.scatter(y_test / 1000000, prediction / 1000000, alpha=0.4)
plt.plot([0, limit], [0, limit], 'r--', label='Ідеальний прогноз')
plt.title('Фактична ціна та прогноз')
plt.xlabel('Фактична ціна, млн AUD')
plt.ylabel('Прогноз, млн AUD')
plt.legend()
plt.show()

importance = pd.Series(final_model.feature_importances_, index=features)
print(importance.sort_values())
plt.figure()
importance.sort_values().plot.barh()
plt.title('Важливість ознак')
plt.xlabel('Відносна важливість')
plt.tight_layout()
plt.show()
