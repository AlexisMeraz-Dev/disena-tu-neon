# Fuentes del diseñador

`index.html` se edita directo; esto solo genera sus letras.

`cd fuentes && python glifos.py` (necesita `numpy scipy scikit-image matplotlib pillow fonttools`) vuelve a crear `letras.json` y una `muestra.png` para leerla.

- `linea.py`: saca la línea central de una tipografía.
- `letras-corregidas.json`: F y G de Corrida, y u, ú, ü de Redonda. Se corrigieron a mano porque no se leían; no las quites.
- `src/`: tipografías de Google Fonts, con licencia abierta.

El repositorio `punto-de-diseno` usa una copia de este diseñador: si corriges una falla aquí, revísala allá.
