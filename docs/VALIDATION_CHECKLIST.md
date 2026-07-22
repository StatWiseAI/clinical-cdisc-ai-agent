# Validation Checklist

## Functional
- [ ] Login works
- [ ] App starts without errors
- [ ] Knowledge files are visible
- [ ] Index builds successfully
- [ ] XPT upload works
- [ ] CSV upload works
- [ ] XLSX upload works
- [ ] Agent responds with no API errors

## Biometrics / Clinical
- [ ] Detects likely CDISC variables such as USUBJID, PARAMCD, AVAL, CNSR when present
- [ ] Separates observed data from assumptions
- [ ] Does not claim validated analysis from preview only
- [ ] Answers use internal document context when available

## Security
- [ ] Default password changed
- [ ] `.env` not committed to Git
- [ ] Server access restricted appropriately
- [ ] HTTPS plan documented if external exposure is needed

## Go-live
- [ ] 20 real user questions tested
- [ ] 3 real internal documents indexed
- [ ] 2 real datasets inspected
- [ ] Known limitations documented
