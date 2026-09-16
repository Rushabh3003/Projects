SELECT 'customers' AS table_name, count(*) FROM raw.customers
UNION ALL SELECT 'orders', count(*) FROM raw.orders
UNION ALL SELECT 'order_items', count(*) FROM raw.order_items;
