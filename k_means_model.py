from sklearn.cluster import KMeans

class KMeansArchitecture:
    """
    Hey there! Welcome to our K-Means Clustering Model, powered by Scikit-Learn!
    
    Imagine you are on a school playground with a big crowd of kids scattered all over. 
    You want to group them into 'K' different teams (let's say 3 teams). But you don't 
    know who belongs to which team yet.
    
    This class is like a control room for a super-smart robot (scikit-learn's KMeans) 
    that will play the game of placing team flags (called "centroids") on the playground.
    
    Attributes:
        k (int): The number of teams (or clusters) we want to make. E.g., k=3 means 3 teams.
        max_iter (int): The maximum number of times we'll let the flags move around.
        tol (float): Short for "tolerance". If the flags barely move, the robot stops early.
        centroids (np.ndarray): The final spots on the playground where the flags are placed.
    """
    def __init__(self, k=3, max_iter=300, tol=1e-4):
        # We save the rules of our game when we create the model.
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        
        # We set up the scikit-learn referee robot with our rules!
        # - n_clusters is the scikit-learn name for 'k' (how many teams we want).
        # - init='k-means++' is a trick to spread the starting flags nicely so they aren't clumped.
        # - n_init=10 means the robot plays the game 10 times from different spots and picks the best one.
        # - tol is our tolerance for stopping early when the flags stop moving.
        # - max_iter is the maximum rounds allowed.
        self.model = KMeans(
            n_clusters=self.k,
            init='k-means++',
            n_init=10,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=42  # A magic seed to keep the random choices identical every run
        )
        self.centroids = None

    def fit(self, X):
        """
        The Main Game Loop (Training)!
        
        This commands the robot to run the flag-placing game on the coordinates of our kids (X).
        
        Parameters:
            X (np.ndarray): The grid coordinates of all the kids.
            
        Returns:
            self: The model itself, with the final flag positions ready!
        """
        # Let the robot play the game!
        self.model.fit(X)
        
        # After the game, the robot tells us where the flags ended up.
        # In scikit-learn, these are stored in cluster_centers_
        self.centroids = self.model.cluster_centers_
        
        return self

    def predict(self, X):
        """
        The Guessing Game (Inference)!
        
        If new kids arrive, the robot measures their distances to the final flags 
        and assigns them to the closest team.
        
        Parameters:
            X (np.ndarray): The coordinates of the new kids.
            
        Returns:
            np.ndarray: The team number (0, 1, 2...) for each new kid.
        """
        # Let the robot predict the closest team for the kids
        return self.model.predict(X)
