import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('students_data/archive/train.csv')

print("ДО заполнения:")
print(df.isnull().sum())

HomePlanet_mode = df['HomePlanet'].mode()[0]
df['HomePlanet'] = df['HomePlanet'].fillna(HomePlanet_mode)
print(f"HomePlanet заполнен модой: {HomePlanet_mode}")

CryoSleep_mode = df['CryoSleep'].mode()[0]
df['CryoSleep'] = df['CryoSleep'].fillna(CryoSleep_mode)
print(f"CryoSleep заполнен модой: {CryoSleep_mode}")

Destination_mode = df['Destination'].mode()[0]
df['Destination'] = df['Destination'].fillna(Destination_mode)
print(f"Destination заполнен модой: {Destination_mode}")

VIP_mode = df['VIP'].mode()[0]
df['VIP'] = df['VIP'].fillna(VIP_mode)
print(f"VIP заполнен модой: {VIP_mode}")

df['Name'] = df['Name'].fillna('Unknown')
print(f"Name заполнен Unknown")

Age_median = df['Age'].median()
df['Age'] = df['Age'].fillna(Age_median)
print(f"Age заполнен медианой: {Age_median}")

RoomService_median = df['RoomService'].median()
df['RoomService'] = df['RoomService'].fillna(RoomService_median)
print(f"RoomService заполнен медианой: {RoomService_median}")

FoodCourt_median = df['FoodCourt'].median()
df['FoodCourt'] = df['FoodCourt'].fillna(FoodCourt_median)
print(f"FoodCourt заполнен медианой: {FoodCourt_median}")

ShoppingMall_median = df['ShoppingMall'].median()
df['ShoppingMall'] = df['ShoppingMall'].fillna(ShoppingMall_median)
print(f"ShoppingMall заполнен медианой: {ShoppingMall_median}")

Spa_median = df['Spa'].median()
df['Spa'] = df['Spa'].fillna(Spa_median)
print(f"Spa заполнен медианой: {Spa_median}")

VRDeck_median = df['VRDeck'].median()
df['VRDeck'] = df['VRDeck'].fillna(VRDeck_median)
print(f"VRDeck заполнен медианой: {VRDeck_median}")

df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)

deck_mode = df['Deck'].mode()[0]
df['Deck'] = df['Deck'].fillna(deck_mode)
print(f"Deck заполнен модой: {deck_mode}")

df['Num'] = pd.to_numeric(df['Num'], errors='coerce')
num_median = df['Num'].median()
df['Num'] = df['Num'].fillna(num_median)
print(f"Num заполнен медианой: {num_median}")

side_mode = df['Side'].mode()[0]
df['Side'] = df['Side'].fillna(side_mode)
print(f"Side заполнен модой: {side_mode}")

df.drop('Cabin', axis=1, inplace=True)

print("\nПОСЛЕ заполнения:")
print(df.isnull().sum())

scaler = MinMaxScaler()
df[['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Num']] = scaler.fit_transform(
    df[['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Num']]
)
print("\nНормализация завершена")

df = pd.get_dummies(df, columns=['HomePlanet'], prefix='Planet', drop_first=True)
df = pd.get_dummies(df, columns=['Destination'], prefix='Dest', drop_first=True)
df = pd.get_dummies(df, columns=['Deck'], prefix='Deck', drop_first=True)
df = pd.get_dummies(df, columns=['Side'], prefix='Side', drop_first=True)
df['CryoSleep'] = df['CryoSleep'].astype(int)
df['VIP'] = df['VIP'].astype(int)
df['Transported'] = df['Transported'].astype(int)
print("Бинарные признаки преобразованы в 0/1")
print("One-hot encoding завершен")

df.to_csv('students_data/archive/train_CLEAN.csv', index=False)

print("\nПервые строки обработанного датасета:")
print(df.head())