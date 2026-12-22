# Uporabniški vmesnik
## Zagon

```bash
npm install
npm run dev
```

Razvojni strežnik je privzeto na `http://localhost:5173`.

## Ukazi

| Ukaz | Namen |
| --- | --- |
| `npm run dev` | Zažene razvojni strežnik. |
| `npm run build` | Pripravi različico za objavo v mapi `dist/`. |
| `npm run preview` | Prikaže pripravljeno različico. |
| `npm run lint` | Preveri kodo z orodjem oxlint. |

Naslov zalednega strežnika nastavi s spremenljivko `VITE_API_URL`. Če je ne
nastaviš, vmesnik uporabi `http://localhost:3000`.
