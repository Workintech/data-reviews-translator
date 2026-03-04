import pandas as pd
import numpy as np
from olist.data import Olist
from olist.order import Order

class Seller:
    def __init__(self):
        self.data = Olist().get_data()
        self.order = Order()

    def get_seller_features(self):
        """Satıcı gelirlerini (komisyon + abonelik) hesaplar."""
        items = self.data['order_items'].copy()
        orders = self.data['orders'].copy()

        # Satış Geliri: Her sipariş fiyatı üzerinden %10 komisyon
        items['sales_fee'] = items['price'] * 0.1

        # Aktif Ay Sayısı: İlk ve son sipariş arasındaki süreyi hesapla
        order_dates = items.merge(orders[['order_id', 'order_purchase_timestamp']], on='order_id')
        order_dates['order_purchase_timestamp'] = pd.to_datetime(order_dates['order_purchase_timestamp'])

        seller_months = order_dates.groupby('seller_id')['order_purchase_timestamp'].agg(['min', 'max'])
        
        # HATA DÜZELTMESİ: 'M' birimi yerine 30 gün ('30D') kullanarak ay farkını hesaplıyoruz
        seller_months['months_active'] = ((seller_months['max'] - seller_months['min']) / np.timedelta64(30, 'D')).apply(np.ceil).astype(int)
        seller_months['months_active'] = seller_months['months_active'].apply(lambda x: 1 if x == 0 else x)

        # Seller bazında toplama
        seller_revenue = items.groupby('seller_id').agg({
            'sales_fee': 'sum',
            'order_id': 'count'
        }).rename(columns={'order_id': 'n_items'})

        seller_features = seller_revenue.merge(seller_months[['months_active']], on='seller_id')
        
        # Abonelik Geliri: Aylık 80 BRL
        seller_features['subscription_fee'] = seller_features['months_active'] * 80
        seller_features['revenues'] = seller_features['sales_fee'] + seller_features['subscription_fee']

        return seller_features

    def get_cost_of_reviews(self):
        """Kötü review'lara bağlı maliyetleri hesaplar."""
        orders = self.order.get_training_data()

        # CEO'nun maliyet tablosu: 1 yıldız=100, 2 yıldız=50, 3 yıldız=40
        cost_map = {1: 100, 2: 50, 3: 40, 4: 0, 5: 0}
        orders['cost_of_reviews'] = orders['review_score'].map(cost_map)

        items = self.data['order_items'][['order_id', 'seller_id']].drop_duplicates()
        order_costs = orders.merge(items, on='order_id')

        return order_costs.groupby('seller_id')['cost_of_reviews'].sum().reset_index()

    def get_training_data(self):
        """Final P&L tablosunu döndürür."""
        features = self.get_seller_features()
        costs = self.get_cost_of_reviews()

        training_data = features.merge(costs, on='seller_id', how='left').fillna(0)
        # Net Kâr: Gelirler - İtibar Maliyetleri
        training_data['profits'] = training_data['revenues'] - training_data['cost_of_reviews']

        return training_data
