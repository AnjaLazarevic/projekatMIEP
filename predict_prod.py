import argparse, joblib, json, os
import pandas as pd, numpy as np

def main(args):
    print('Loading model from', args.model)
    pipe, numeric_feats, categorical_feats, meta = joblib.load(args.model)
    print('Model metadata best_model:', meta.get('best_model'))

    test = pd.read_csv(args.test)
    for c in numeric_feats + categorical_feats:
        if c not in test.columns:
            print(f'Column {c} not found in test - filling with NaN')
            test[c] = np.nan

    X_test = test[numeric_feats + categorical_feats]
    preds_log = pipe.predict(X_test)
    preds = np.expm1(preds_log)
    out = pd.DataFrame({'Id': test['Id'], 'SalePrice': preds})
    out.to_csv(args.out, index=False)
    print('Saved submission to', args.out)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='best_model.joblib', help='Path to saved .joblib model')
    p.add_argument('--test', default='test.csv', help='Path to test.csv')
    p.add_argument('--out', default='submission.csv', help='Path to output submission.csv')
    args = p.parse_args()
    main(args)
