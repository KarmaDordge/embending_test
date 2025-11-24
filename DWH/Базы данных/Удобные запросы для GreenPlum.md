Сравнение схем без ddl
 psql -h  10.200.106.35 -d dev_irb_data -c "copy (select * from information_schema.columns where table_schema='public' order by 1,2,3,5) to stdout with delimiter '|';"> schema1.log  psql -h  10.200.106.30 -d irb_data -c "copy (select * from information_schema.columns where table_schema='public' order by 1,2,3,5) to stdout with delimiter '|';"> schema2.log  diff -ibwb schema1.log schema2.log > changes.diff


#GP