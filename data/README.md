New data batches go here as `data/batch_XX.csv` with the header `image_id,label`
(for example `apple_pie/1005649,apple_pie`). Pushing a commit that adds or changes a CSV file
in this folder triggers the Jenkins retrain-and-redeploy pipeline.
