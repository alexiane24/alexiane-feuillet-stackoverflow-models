# load the datas and do the train/test split (same split for the 2 models)
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
MIN_POSTS_PER_TAG = 30  # tags with less posts are removed, not enough exemples


def load_posts(path="data/stackoverflow_posts.csv", min_posts=MIN_POSTS_PER_TAG):
    df = pd.read_csv(path)
    df = df.dropna(subset=["tag_name", "title"])
    # 1 line per post, we take the first tag (position 0) as the label
    posts = df[df.tag_position == 0][["post_id", "title", "tag_name"]].drop_duplicates("post_id")
    counts = posts.tag_name.value_counts()
    keep = counts[counts >= min_posts].index
    posts = posts[posts.tag_name.isin(keep)].reset_index(drop=True)
    # we keep all the tags of the post for the "any tag" metric
    all_tags = df.groupby("post_id").tag_name.apply(set)
    posts["all_tags"] = posts.post_id.map(all_tags)
    return posts


def split(posts, test_size=0.2):
    return train_test_split(posts, test_size=test_size, random_state=SEED, stratify=posts.tag_name)
