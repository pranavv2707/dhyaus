sim = txt_t @ img_t.T

topk_t2i = torch.topk(sim, k=10, dim=1).indices.numpy()
gt = np.array(whichimage)[:, None]
t2i = {
    f"R@{k}": round(float((topk_t2i[:, :k] == gt).any(axis=1).mean() * 100), 2)
    for k in (1, 5, 10)
}

topk_i2t = torch.topk(sim.T, k=10, dim=1).indices.tolist()
i2t = {
    f"R@{k}": round(
        sum(
            any(p in captionsforeachimage[i] for p in topk_i2t[i][:k])
            for i in range(len(captionsforeachimage))
        ) / len(captionsforeachimage) * 100,
        2,
    )
    for k in (1, 5, 10)
}

metrics = {
    "dataset": "RSICD",
    "split": "test",
    "num_images": len(test_images),
    "num_captions": len(all_captions),
    "text_to_image": t2i,
    "image_to_text": i2t,
}

Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(metrics, indent=2))
print("Text -> Image:", t2i)
print("Image -> Text:", i2t)